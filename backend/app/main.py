import json
import os
import time
import tempfile
import threading
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from sqlalchemy import inspect, text
from pydantic import BaseModel, Field

from .database import Base, engine, get_db, SessionLocal
from .models import Dataset, Scan, TrainingRun, FewShotAdaptation, Experiment, SystemConfiguration
from .services.training import (
    IMAGE_SUFFIXES,
    find_yolo_dataset_yaml,
    training_data_yaml,
    yolo_class_distribution,
    write_training_data_yaml,
)
from .services.open_set import classify_confidence
from .services.analytics import median_inference_ms, validation_metrics

Base.metadata.create_all(bind=engine)
if "metrics_json" not in {column["name"] for column in inspect(engine).get_columns("training_runs")}:
    with engine.begin() as connection:
        connection.execute(text("ALTER TABLE training_runs ADD COLUMN metrics_json TEXT NOT NULL DEFAULT '{}'"))
with SessionLocal() as migration_db:
    for legacy_run in migration_db.query(TrainingRun).filter(TrainingRun.status == "not_started").all():
        legacy_run.status = "blocked"
        legacy_run.logs = "Legacy placeholder record; no training was executed."
    migration_db.commit()


def _bundled_dataset_root() -> Path | None:
    project_root = Path(__file__).resolve().parents[2]
    candidates = (
        project_root / "datasets" / "xray-baggage",
        project_root / "data" / "raw" / "xray-baggage-detection-v1",
    )
    return next((path.resolve() for path in candidates if path.is_dir()), None)


def _register_bundled_dataset():
    dataset_root = _bundled_dataset_root()
    if dataset_root is None:
        return

    with SessionLocal() as db:
        existing = db.query(Dataset).filter(
            Dataset.name == "X-ray Baggage Detection v1"
        ).first()
        if existing is None:
            existing = db.query(Dataset).filter(Dataset.path == str(dataset_root)).first()
        if (
            existing
            and Path(existing.path).resolve() == dataset_root
            and existing.status == "valid"
        ):
            return

        try:
            _, info = training_data_yaml(dataset_root)
            image_count = sum(split["images"] for split in info["split_counts"].values())
            annotation_count = sum(split["annotations"] for split in info["split_counts"].values())
            status = "valid"
        except ValueError:
            image_count = sum(
                path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
                for path in dataset_root.rglob("*")
            )
            annotation_count = sum(
                path.is_file() and "labels" in path.parts and path.suffix.lower() == ".txt"
                for path in dataset_root.rglob("*")
            )
            status = "invalid"

        if existing is None:
            existing = Dataset(
                name="X-ray Baggage Detection v1",
                path=str(dataset_root),
                format="YOLO",
            )
            db.add(existing)
        existing.path = str(dataset_root)
        existing.image_count = image_count
        existing.annotation_count = annotation_count
        existing.status = status
        db.commit()


_register_bundled_dataset()

app = FastAPI(title="Meta-XRay API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_loaded_model = None
_loaded_model_path = None
_training_lock = threading.Lock()
_training_cancel = threading.Event()
_active_training_id: int | None = None
UNKNOWN_CONFIDENCE_SETTING = "unknown_confidence_threshold"
DEFAULT_UNKNOWN_CONFIDENCE_THRESHOLD = 0.25
MIN_UNKNOWN_PROPOSAL_CONFIDENCE = 0.05


def _unknown_confidence_threshold(db: Session) -> float:
    setting = db.query(SystemConfiguration).filter(
        SystemConfiguration.key == UNKNOWN_CONFIDENCE_SETTING
    ).first()
    if not setting:
        return DEFAULT_UNKNOWN_CONFIDENCE_THRESHOLD
    try:
        threshold = float(setting.value)
    except ValueError as exc:
        raise HTTPException(500, "Stored unknown confidence threshold is invalid.") from exc
    if not MIN_UNKNOWN_PROPOSAL_CONFIDENCE <= threshold <= 1:
        raise HTTPException(500, "Stored unknown confidence threshold must be between 0.05 and 1.")
    return threshold

@app.get("/api/health")
def health():
    return {"status": "operational", "timestamp": datetime.utcnow().isoformat()}

@app.get("/api/system/status")
def system_status():
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        cuda_available = torch.cuda.is_available()
    except Exception:
        device = "cpu"
        cuda_available = False
    return {
        "api": "connected",
        "database": "connected",
        "model": _loaded_model_path if _loaded_model is not None else "NOT LOADED",
        "device": device,
        "cuda_available": cuda_available,
    }

@app.get("/api/datasets")
def datasets(db: Session = Depends(get_db)):
    _register_bundled_dataset()
    rows = db.query(Dataset).order_by(Dataset.created_at.desc()).all()
    response = []
    for r in rows:
        training_ready = False
        training_message = "YOLO data.yaml is required for training."
        classes = []
        class_count = 0
        split_counts = {}
        try:
            _, info = training_data_yaml(Path(r.path))
            training_ready = True
            training_message = "YOLO dataset configuration validated."
            classes = info["classes"]
            class_count = info["nc"]
            split_counts = info["split_counts"]
        except ValueError as exc:
            training_message = str(exc)
        response.append({
            "id": r.id, "name": r.name, "path": r.path, "format": r.format,
            "image_count": r.image_count, "annotation_count": r.annotation_count,
            "status": r.status, "created_at": r.created_at.isoformat(),
            "training_ready": training_ready, "training_message": training_message,
            "classes": classes, "nc": class_count, "split_counts": split_counts,
        })
    return response

@app.get("/api/datasets/catalog")
def dataset_catalog():
    return [
        {"name": "PIDray", "kind": "Primary research", "format": "PIDray / COCO",
         "official_url": "https://github.com/lzw-lzw/PIDray",
         "uses": ["Base training", "Few-shot experiments", "Open-set experiments", "Object detection"]},
        {"name": "SIXray", "kind": "External generalization", "format": "Dataset-specific",
         "official_url": "https://github.com/MeioJane/SIXray",
         "uses": ["External evaluation", "Domain variation", "Cross-dataset testing"]},
        {"name": "OPIXray", "kind": "Additional external evaluation", "format": "Dataset-specific",
         "official_url": "https://github.com/OPIXray-author/OPIXray",
         "uses": ["External evaluation", "Domain variation", "Cross-dataset testing"]},
    ]

@app.post("/api/datasets/import")
def import_dataset(name: str, path: str, format: str = "unknown", db: Session = Depends(get_db)):
    root = Path(path).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise HTTPException(400, "Dataset directory does not exist")
    if format.lower() in {"yolo", "yolov8"}:
        try:
            _, info = training_data_yaml(root)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        image_count = sum(split["images"] for split in info["split_counts"].values())
        annotation_count = sum(split["annotations"] for split in info["split_counts"].values())
        status = "valid"
    else:
        image_count = sum(
            p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES for p in root.rglob("*")
        )
        annotation_count = sum(
            p.is_file() and p.suffix.lower() in {".txt", ".json", ".xml"}
            for p in root.rglob("*")
        )
        status = "valid" if image_count else "missing_images"

    row = db.query(Dataset).filter(Dataset.path == str(root)).first()
    if row is None:
        row = Dataset(name=name, path=str(root), format=format)
        db.add(row)
    row.name = name
    row.format = format
    row.image_count = image_count
    row.annotation_count = annotation_count
    row.status = status
    db.commit()
    db.refresh(row)
    return {"id": row.id, "name": name, "image_count": image_count,
            "annotation_count": annotation_count, "status": status}

@app.post("/api/datasets/validate")
def validate_dataset(path: str):
    root = Path(path).expanduser().resolve()
    if not root.exists():
        raise HTTPException(400, "Path does not exist")
    try:
        find_yolo_dataset_yaml(root)
    except ValueError:
        images = sum(
            item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES
            for item in root.rglob("*")
        )
        return {
            "valid": bool(images),
            "image_count": images,
            "missing": [] if images else ["No supported images found"],
        }
    try:
        _, info = training_data_yaml(root)
    except ValueError as exc:
        return {"valid": False, "image_count": 0, "missing": [str(exc)]}
    return {
        "valid": True,
        "image_count": sum(split["images"] for split in info["split_counts"].values()),
        "annotation_count": sum(split["annotations"] for split in info["split_counts"].values()),
        "nc": info["nc"],
        "classes": info["classes"],
        "split_counts": info["split_counts"],
        "missing": [],
    }

@app.get("/api/datasets/{dataset_id}/statistics")
def dataset_statistics(dataset_id: int, db: Session = Depends(get_db)):
    row = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not row:
        raise HTTPException(404, "Dataset not found")
    if row.format.lower() not in {"yolo", "yolov8"}:
        return {
            "id": row.id, "name": row.name, "format": row.format,
            "image_count": row.image_count, "annotation_count": row.annotation_count,
            "status": row.status, "class_distribution": {},
        }
    try:
        _, info = training_data_yaml(Path(row.path))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {
        "id": row.id, "name": row.name, "format": row.format,
        "image_count": row.image_count, "annotation_count": row.annotation_count,
        "status": row.status, "nc": info["nc"], "classes": info["classes"],
        "split_counts": info["split_counts"],
        "class_distribution": yolo_class_distribution(info),
    }

@app.post("/api/scanner/predict")
async def predict(file: UploadFile = File(...), db: Session = Depends(get_db)):
    if file.content_type not in {"image/png", "image/jpeg"}:
        raise HTTPException(415, "Only PNG, JPG, and JPEG files are supported")
    content = await file.read()
    if len(content) > 20 * 1024 * 1024:
        raise HTTPException(413, "Image exceeds 20 MB")
    started = time.perf_counter()
    detections = []
    known_count = 0
    unknown_count = 0
    threshold = _unknown_confidence_threshold(db)
    status = "MODEL NOT LOADED"
    message = "Load a trained checkpoint before running inference."
    if _loaded_model is not None:
        try:
            suffix = Path(file.filename or "upload.jpg").suffix.lower()
            if suffix not in {".jpg", ".jpeg", ".png"}:
                suffix = ".jpg"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(content)
                tmp_path = tmp.name
            results = _loaded_model.predict(
                tmp_path, conf=MIN_UNKNOWN_PROPOSAL_CONFIDENCE, verbose=False
            )
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            status = "INFERENCE COMPLETE"
            for result in results:
                names = result.names
                for box in result.boxes:
                    cls_id = int(box.cls[0].item())
                    confidence = float(box.conf[0].item())
                    category = classify_confidence(confidence, threshold)
                    detections.append({
                        "label": names.get(cls_id, str(cls_id)),
                        "confidence": confidence,
                        "category": category,
                        "box": [float(v) for v in box.xyxy[0].tolist()],
                    })
            known_count = sum(d["category"] == "KNOWN" for d in detections)
            unknown_count = len(detections) - known_count
            message = (
                f"{known_count} known detection(s); {unknown_count} potential unknown alert(s) "
                f"below confidence {threshold:.2f}."
                if detections
                else (
                    f"No detections met the {MIN_UNKNOWN_PROPOSAL_CONFIDENCE:.2f} "
                    f"proposal floor. Alert threshold: {threshold:.2f}."
                )
            )
        except Exception as exc:
            status = "INFERENCE FAILED"
            message = f"Checkpoint inference failed: {exc}"
    row = Scan(filename=file.filename, status=status, detection_count=len(detections),
               unknown_count=unknown_count, model_name=_loaded_model_path,
               inference_ms=(time.perf_counter() - started) * 1000,
               detections_json=json.dumps(detections))
    db.add(row)
    db.commit()
    db.refresh(row)
    return {"scan_id": row.id, "status": status,
            "detections": detections, "inference_ms": row.inference_ms,
            "message": message}

@app.get("/api/scanner/history")
def scan_history(db: Session = Depends(get_db)):
    rows = db.query(Scan).order_by(Scan.created_at.desc()).all()
    return [
        {"id": r.id, "filename": r.filename, "status": r.status,
         "detection_count": r.detection_count, "unknown_count": r.unknown_count,
         "inference_ms": r.inference_ms, "created_at": r.created_at.isoformat()}
        for r in rows
    ]

@app.get("/api/scanner/{scan_id}")
def scan_detail(scan_id: int, db: Session = Depends(get_db)):
    row = db.query(Scan).filter(Scan.id == scan_id).first()
    if not row:
        raise HTTPException(404, "Scan not found")
    return {"id": row.id, "filename": row.filename, "status": row.status,
            "detections": json.loads(row.detections_json),
            "inference_ms": row.inference_ms, "created_at": row.created_at.isoformat()}

@app.get("/api/analytics/overview")
def analytics_overview(db: Session = Depends(get_db)):
    scans = db.query(Scan).all()
    datasets = db.query(Dataset).all()
    return {
        "images_processed": len(scans),
        "detected_objects": sum(s.detection_count for s in scans),
        "known_detections": sum(max(0, s.detection_count - s.unknown_count) for s in scans),
        "novel_classes": None,
        "unknown_detections": sum(s.unknown_count for s in scans),
        "unknown_alerts_available": True,
        "unknown_alert_mode": "confidence-baseline",
        "model_accuracy": None,
        "model_status": "NOT LOADED",
        "dataset_count": len(datasets),
    }

class TrainingRequest(BaseModel):
    dataset_id: int
    architecture: str = "YOLOv8n"
    epochs: int = Field(default=100, ge=1, le=1000)
    batch_size: int = Field(default=16, ge=1, le=256)
    image_size: int = Field(default=640, ge=32, le=2048)
    learning_rate: float = Field(default=0.001, gt=0, le=1)
    pretrained_checkpoint: str | None = None

class FewShotRequest(BaseModel):
    base_model: str = ""
    novel_class: str
    shots: int = 5
    support_count: int = 0

class ExperimentRequest(BaseModel):
    name: str
    experiment_type: str
    dataset_id: int | None = None
    model_name: str | None = None
    configuration: dict = {}

class ConfigRequest(BaseModel):
    key: str
    value: str

class ModelLoadRequest(BaseModel):
    checkpoint: str

@app.post("/api/models/load")
def load_model(req: ModelLoadRequest):
    global _loaded_model, _loaded_model_path
    checkpoint = Path(req.checkpoint)
    if not checkpoint.is_file():
        raise HTTPException(404, "Checkpoint file does not exist")
    if checkpoint.suffix.lower() != ".pt":
        raise HTTPException(422, "Checkpoint must be a .pt YOLO file")
    try:
        from ultralytics import YOLO
        _loaded_model = YOLO(str(checkpoint))
        _loaded_model_path = str(checkpoint)
    except Exception as exc:
        _loaded_model = None
        _loaded_model_path = None
        raise HTTPException(500, f"Failed to load checkpoint: {exc}")
    return {"status": "loaded", "checkpoint": str(checkpoint)}

@app.get("/api/models")
def models(db: Session = Depends(get_db)):
    runs = db.query(TrainingRun).filter(TrainingRun.status != "blocked").order_by(TrainingRun.created_at.desc()).all()
    response = []
    for run in runs:
        best_checkpoint, last_checkpoint = _training_checkpoint_paths(run)
        response.append({
            "id": run.id,
            "name": run.architecture,
            "status": run.status,
            "checkpoint": best_checkpoint or last_checkpoint,
            "best_checkpoint": best_checkpoint,
            "last_checkpoint": last_checkpoint,
            "created_at": run.created_at.isoformat(),
        })
    return response


def _training_checkpoint_paths(run: TrainingRun) -> tuple[str | None, str | None]:
    if run.checkpoint:
        weights_dir = Path(run.checkpoint).parent
    else:
        output_root = Path(__file__).resolve().parents[2] / "runs" / "detect"
        weights_dir = output_root / f"train_{run.id}" / "weights"
    best_checkpoint = weights_dir / "best.pt"
    last_checkpoint = weights_dir / "last.pt"
    return (
        str(best_checkpoint) if best_checkpoint.is_file() else None,
        str(last_checkpoint) if last_checkpoint.is_file() else None,
    )

def _update_training(run_id: int, **values):
    with SessionLocal() as db:
        run = db.query(TrainingRun).filter(TrainingRun.id == run_id).first()
        if run:
            for key, value in values.items():
                setattr(run, key, value)
            db.commit()


def _run_yolo_training(run_id: int, dataset_yaml: str, architecture: str,
                       epochs: int, batch_size: int, image_size: int,
                       learning_rate: float, pretrained_checkpoint: str | None):
    global _active_training_id
    try:
        from ultralytics import YOLO
        import torch

        weights = pretrained_checkpoint or {
            "YOLOv8n": "yolov8n.pt",
            "YOLOv8s": "yolov8s.pt",
            "YOLOv11n": "yolo11n.pt",
        }[architecture]
        model = YOLO(weights)
        with SessionLocal() as db:
            run = db.query(TrainingRun).filter(TrainingRun.id == run_id).first()
            if not run:
                return
            output_root = Path(__file__).resolve().parents[2] / "runs" / "detect"
            run_name = f"train_{run_id}"
            normalized_dataset_yaml = write_training_data_yaml(
                Path(dataset_yaml),
                output_root / "configs" / f"dataset_{run_id}.yaml",
            )
            run.status = "running"
            run.logs = f"Starting {architecture} training on {dataset_yaml}\n"
            db.commit()
        if _training_cancel.is_set():
            _update_training(run_id, status="stopped", logs="Training stopped before the first epoch.\n")
            return

        def epoch_complete(trainer):
            epoch = int(trainer.epoch) + 1
            total = int(trainer.epochs)
            metrics = getattr(trainer, "metrics", {}) or {}
            epoch_metrics = {}
            if getattr(trainer, "tloss", None) is not None:
                epoch_metrics.update(trainer.label_loss_items(trainer.tloss, prefix="train"))
            for key, value in metrics.items():
                try:
                    epoch_metrics[str(key)] = float(value)
                except (TypeError, ValueError):
                    continue
            summary = ", ".join(
                f"{key}={value:.4f}" for key, value in epoch_metrics.items()
            )
            previous = ""
            with SessionLocal() as db:
                run = db.query(TrainingRun).filter(TrainingRun.id == run_id).first()
                if not run:
                    trainer.stop = True
                    return
                if _training_cancel.is_set():
                    run.status = "stopping"
                    trainer.stop = True
                previous = run.logs
                run.progress = min(99.0, epoch / total * 100)
                run.logs = f"{previous}Epoch {epoch}/{total}" + (f" — {summary}" if summary else "") + "\n"
                run.metrics_json = json.dumps(epoch_metrics)
                db.commit()

        model.add_callback("on_fit_epoch_end", epoch_complete)
        result = model.train(
            data=str(normalized_dataset_yaml),
            epochs=epochs,
            batch=batch_size,
            imgsz=image_size,
            lr0=learning_rate,
            project=str(output_root),
            name=run_name,
            exist_ok=True,
            device="0" if torch.cuda.is_available() else "cpu",
            workers=0 if os.name == "nt" else 4,
            plots=True,
            save=True,
        )
        save_dir = Path(model.trainer.save_dir)
        best_checkpoint = save_dir / "weights" / "best.pt"
        last_checkpoint = save_dir / "weights" / "last.pt"
        if not best_checkpoint.is_file() or not last_checkpoint.is_file():
            raise RuntimeError(
                "Training ended without both best.pt and last.pt checkpoints."
            )
        metric_values = {}
        if getattr(model.trainer, "tloss", None) is not None:
            metric_values.update(
                model.trainer.label_loss_items(model.trainer.tloss, prefix="train")
            )
        for metrics in (
            getattr(model.trainer, "metrics", {}) or {},
            getattr(result, "results_dict", {}) or {},
        ):
            for key, value in metrics.items():
                try:
                    metric_values[str(key)] = float(value)
                except (TypeError, ValueError):
                    continue
        with SessionLocal() as db:
            run = db.query(TrainingRun).filter(TrainingRun.id == run_id).first()
            if run:
                was_stopped = _training_cancel.is_set()
                run.status = "stopped" if was_stopped else "completed"
                run.progress = 100 if not was_stopped else run.progress
                run.checkpoint = str(best_checkpoint)
                run.metrics_json = json.dumps(metric_values)
                run.logs += (
                    f"Training {'stopped' if was_stopped else 'completed'}.\n"
                    f"Output: {save_dir}\n"
                    + (f"Final metrics: {json.dumps(metric_values)}\n" if metric_values else "")
                    + f"Best checkpoint: {best_checkpoint}\n"
                    + f"Last checkpoint: {last_checkpoint}\n"
                )
                db.commit()
    except Exception as exc:
        with SessionLocal() as db:
            run = db.query(TrainingRun).filter(TrainingRun.id == run_id).first()
            if run:
                run.status = "failed"
                run.logs = f"{run.logs}Training failed: {exc}\n"
                db.commit()
    finally:
        with _training_lock:
            if _active_training_id == run_id:
                _training_cancel.clear()
                _active_training_id = None


@app.post("/api/models/train")
def start_training(req: TrainingRequest, background_tasks: BackgroundTasks,
                   db: Session = Depends(get_db)):
    global _active_training_id
    dataset = db.query(Dataset).filter(Dataset.id == req.dataset_id).first()
    if not dataset:
        raise HTTPException(404, "Dataset not found")
    try:
        dataset_yaml, _ = training_data_yaml(Path(dataset.path))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if req.architecture not in {"YOLOv8n", "YOLOv8s", "YOLOv11n"}:
        raise HTTPException(422, "Unsupported YOLO architecture")
    if req.pretrained_checkpoint and not Path(req.pretrained_checkpoint).is_file():
        raise HTTPException(404, "Pretrained checkpoint file does not exist")

    with _training_lock:
        if _active_training_id is not None:
            raise HTTPException(409, "A training run is already active")
        run = TrainingRun(dataset_id=req.dataset_id, architecture=req.architecture,
                          epochs=req.epochs, batch_size=req.batch_size,
                          image_size=req.image_size, learning_rate=req.learning_rate,
                          status="queued", progress=0,
                          logs="Training job queued.\n")
        db.add(run)
        db.commit()
        db.refresh(run)
        _active_training_id = run.id
        _training_cancel.clear()
        background_tasks.add_task(
            _run_yolo_training, run.id, str(dataset_yaml), req.architecture,
            req.epochs, req.batch_size, req.image_size, req.learning_rate,
            req.pretrained_checkpoint,
        )
    return {"id": run.id, "status": run.status, "message": "Training job queued."}

@app.get("/api/models/train/status")
def training_status(run_id: int | None = None, db: Session = Depends(get_db)):
    query = db.query(TrainingRun).filter(TrainingRun.status != "blocked").order_by(TrainingRun.created_at.desc())
    run = query.filter(TrainingRun.id == run_id).first() if run_id else query.first()
    if not run:
        return {"id": None, "status": "idle", "progress": 0, "logs": [], "metrics": {}}
    best_checkpoint, last_checkpoint = _training_checkpoint_paths(run)
    return {"id": run.id, "status": run.status, "progress": run.progress,
            "logs": run.logs.splitlines(), "metrics": json.loads(run.metrics_json or "{}"),
            "architecture": run.architecture, "checkpoint": run.checkpoint,
            "best_checkpoint": best_checkpoint, "last_checkpoint": last_checkpoint}

@app.post("/api/models/train/stop")
def stop_training(db: Session = Depends(get_db)):
    global _active_training_id
    with _training_lock:
        if _active_training_id is None:
            stale_run = db.query(TrainingRun).filter(
                TrainingRun.status.in_(["queued", "running", "stopping"])
            ).order_by(TrainingRun.created_at.desc()).first()
            if stale_run:
                stale_run.status = "stopped"
                stale_run.logs = f"{stale_run.logs}Training stop requested.\n"
                db.commit()
                return {"status": "stopped", "id": stale_run.id}
            return {"status": "idle", "message": "No active training run."}
        _training_cancel.set()
        stopped_id = _active_training_id
        _update_training(stopped_id, status="stopped")
        _active_training_id = None
        return {"status": "stopped", "id": stopped_id}

@app.post("/api/few-shot/adapt")
async def adapt_few_shot(req: FewShotRequest, db: Session = Depends(get_db)):
    if req.shots not in {1, 5, 10}:
        raise HTTPException(422, "shots must be 1, 5, or 10")
    row = FewShotAdaptation(base_model=req.base_model or "not_selected",
                            novel_class=req.novel_class, shots=req.shots,
                            support_count=req.support_count,
                            status="blocked" if req.support_count == 0 else "ready_for_evaluation",
                            metrics_json=json.dumps({
                                "accuracy": None, "precision": None, "recall": None,
                                "f1": None, "status": "No query evaluation completed"
                            }))
    db.add(row)
    db.commit()
    db.refresh(row)
    return {"id": row.id, "status": row.status, "shots": row.shots,
            "support_count": row.support_count,
            "message": "Adaptation is blocked until support images and a real feature checkpoint are available."}

@app.get("/api/few-shot/results")
def few_shot_results(db: Session = Depends(get_db)):
    rows = db.query(FewShotAdaptation).order_by(FewShotAdaptation.created_at.desc()).all()
    return [{"id": r.id, "base_model": r.base_model, "novel_class": r.novel_class,
             "shots": r.shots, "support_count": r.support_count, "status": r.status,
             "metrics": json.loads(r.metrics_json), "created_at": r.created_at.isoformat()}
            for r in rows]

@app.post("/api/open-set/predict")
def open_set_predict(db: Session = Depends(get_db)):
    threshold = _unknown_confidence_threshold(db)
    return {
        "status": "confidence_baseline_active",
        "decision": "available_in_scanner",
        "message": "Scanner predictions below the confidence threshold are flagged as potential unknowns.",
        "threshold": threshold,
    }

@app.post("/api/open-set/calibrate")
def calibrate_open_set(threshold: float = DEFAULT_UNKNOWN_CONFIDENCE_THRESHOLD,
                       db: Session = Depends(get_db)):
    if not MIN_UNKNOWN_PROPOSAL_CONFIDENCE <= threshold <= 1:
        raise HTTPException(422, "threshold must be between 0.05 and 1")
    setting = db.query(SystemConfiguration).filter(
        SystemConfiguration.key == UNKNOWN_CONFIDENCE_SETTING
    ).first()
    if setting:
        setting.value = str(threshold)
    else:
        db.add(SystemConfiguration(key=UNKNOWN_CONFIDENCE_SETTING, value=str(threshold)))
    db.commit()
    return {
        "status": "confidence_baseline_active",
        "threshold": threshold,
        "warning": (
            f"Saved confidence threshold {threshold:.2f}. Lower-confidence detections will be "
            "flagged as potential unknowns; this is a heuristic, not validated open-set recognition."
        ),
    }

@app.post("/api/experiments")
def create_experiment(req: ExperimentRequest, db: Session = Depends(get_db)):
    row = Experiment(name=req.name, experiment_type=req.experiment_type,
                     dataset_id=req.dataset_id, model_name=req.model_name,
                     configuration_json=json.dumps(req.configuration),
                     status="created")
    db.add(row)
    db.commit()
    db.refresh(row)
    return {"id": row.id, "name": row.name, "status": row.status}

@app.get("/api/experiments")
def list_experiments(db: Session = Depends(get_db)):
    rows = db.query(Experiment).order_by(Experiment.created_at.desc()).all()
    return [{"id": r.id, "name": r.name, "experiment_type": r.experiment_type,
             "status": r.status, "dataset_id": r.dataset_id,
             "configuration": json.loads(r.configuration_json),
             "metrics": json.loads(r.metrics_json),
             "created_at": r.created_at.isoformat()} for r in rows]

@app.get("/api/experiments/{experiment_id}")
def get_experiment(experiment_id: int, db: Session = Depends(get_db)):
    row = db.query(Experiment).filter(Experiment.id == experiment_id).first()
    if not row:
        raise HTTPException(404, "Experiment not found")
    return {"id": row.id, "name": row.name, "experiment_type": row.experiment_type,
            "status": row.status, "configuration": json.loads(row.configuration_json),
            "metrics": json.loads(r.metrics_json) if (r := row) else {}}

@app.post("/api/experiments/{experiment_id}/run")
def run_experiment(experiment_id: int, db: Session = Depends(get_db)):
    row = db.query(Experiment).filter(Experiment.id == experiment_id).first()
    if not row:
        raise HTTPException(404, "Experiment not found")
    row.status = "blocked"
    row.metrics_json = json.dumps({"status": "Requires real dataset splits and model checkpoints"})
    db.commit()
    return {"id": row.id, "status": row.status, "metrics": json.loads(row.metrics_json)}

@app.get("/api/analytics/metrics")
def analytics_metrics(db: Session = Depends(get_db)):
    runs = db.query(TrainingRun).filter(
        TrainingRun.status.in_(["completed", "stopped"])
    ).order_by(TrainingRun.created_at.desc()).all()
    training_run = None
    training_metrics = validation_metrics({})
    for run in runs:
        parsed_metrics = validation_metrics(json.loads(run.metrics_json or "{}"))
        if any(value is not None for value in parsed_metrics.values()):
            training_run = run
            training_metrics = parsed_metrics
            break

    scan_rows = db.query(Scan.inference_ms).filter(
        Scan.status == "INFERENCE COMPLETE",
        Scan.inference_ms.isnot(None),
    ).order_by(Scan.created_at.desc()).limit(100).all()
    inference_values = [row[0] for row in scan_rows]
    experiments = db.query(Experiment).all()
    return {
        **training_metrics,
        "auroc": None,
        "oscr": None,
        "inference_ms": median_inference_ms(inference_values),
        "inference_sample_count": len(inference_values),
        "training_run": ({
            "id": training_run.id,
            "architecture": training_run.architecture,
            "status": training_run.status,
            "epochs": training_run.epochs,
        } if training_run else None),
        "experiments": len(experiments),
    }

@app.get("/api/analytics/confusion-matrix")
def confusion_matrix():
    return {"available": False, "matrix": None,
            "message": "No evaluated model data is available."}

@app.get("/api/settings")
def get_settings(db: Session = Depends(get_db)):
    rows = db.query(SystemConfiguration).all()
    return {r.key: r.value for r in rows}

@app.post("/api/settings")
def save_setting(req: ConfigRequest, db: Session = Depends(get_db)):
    row = db.query(SystemConfiguration).filter(SystemConfiguration.key == req.key).first()
    if row:
        row.value = req.value
    else:
        row = SystemConfiguration(key=req.key, value=req.value)
        db.add(row)
    db.commit()
    return {"key": req.key, "value": req.value}

@app.delete("/api/scanner/{scan_id}")
def delete_scan(scan_id: int, db: Session = Depends(get_db)):
    row = db.query(Scan).filter(Scan.id == scan_id).first()
    if not row:
        raise HTTPException(404, "Scan not found")
    db.delete(row)
    db.commit()
    return {"deleted": True, "id": scan_id}

@app.post("/api/reports/export")
def export_report(format: str = "csv"):
    if format.lower() not in {"csv", "pdf"}:
        raise HTTPException(422, "format must be csv or pdf")
    return {"available": False,
            "message": "Report export requires completed experiment data.",
            "format": format.lower()}
