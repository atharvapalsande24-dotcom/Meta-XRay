# XRAY
cargo

# Meta-XRay

Research-oriented X-ray cargo inspection application with a retro-futuristic frontend and FastAPI backend.

## Implemented in this phase

- React/Vite/TypeScript control-room interface
- Dashboard with live database-backed overview values
- X-ray upload and scan-history workflow
- Honest `MODEL NOT LOADED` inference response
- Local dataset directory import and validation
- SQLite persistence
- FastAPI health and scanner/dataset APIs
- Placeholder research modules that do not generate synthetic metrics

## Run

### Backend

```powershell
cd E:\DSCP\backend
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

API documentation: `http://localhost:8000/docs`

### Frontend

```powershell
cd E:\DSCP\frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

## Real model inference

Place a trained Ultralytics `.pt` checkpoint on the local machine. Use **Model Training → LOAD CHECKPOINT**, or call:

```powershell
Invoke-RestMethod -Method Post -Uri 'http://localhost:8000/api/models/load' -ContentType 'application/json' -Body '{"checkpoint":"E:/models/checkpoints/trained.pt"}'
```

The scanner then runs the loaded YOLO model. Without a checkpoint it continues to report `MODEL NOT LOADED` and never fabricates detections.

## YOLO training

The training module currently supports Ultralytics YOLO datasets with a `data.yaml` at the imported dataset root. It validates `train` and `val` directories, class names, and at least one matching YOLO image/label pair for each split. Use the standard layout:

```text
dataset/
  data.yaml
  images/
    train/
    val/
  labels/
    train/
    val/
```

In the YAML, set `path` (optional), `train`, `val`, `nc`, and `names`. Import the dataset, choose it under **Model Training**, configure epochs/batch/image size/learning rate, and start. Training runs in the background; the screen polls actual epoch progress, validation metrics, status, and checkpoint path. The default pretrained YOLO weights are fetched by Ultralytics when not already cached. To stop, use **STOP**. Outputs are saved under `E:\DSCP\runs\detect`.

The **X-ray Baggage Detection v1** dataset is detected and registered automatically from `datasets/xray-baggage`. It contains 6,181 training, 1,766 validation, and 883 test images with YOLO annotations. Dataset statistics and class names are shown in **Datasets** and **Model Training**. The export is provided under CC BY 4.0; source and attribution are included in the dataset directory. Existing exports at `data/raw/xray-baggage-detection-v1` remain supported as a fallback.

Training displays actual per-epoch training losses and validation metrics from Ultralytics. Both `best.pt` and `last.pt` are saved under the run's `weights` directory, and completed checkpoints can be selected and loaded in **X-Ray Scanner**. Inference remains disabled until a real checkpoint is loaded; no detections or metrics are fabricated.

## Dataset setup

Download datasets only from their official sources:

- PIDray: https://github.com/lzw-lzw/PIDray
- SIXray: https://github.com/MeioJane/SIXray
- OPIXray: https://github.com/OPIXray-author/OPIXray

Import a local dataset directory through `/datasets`. Dataset conversion, base training, few-shot adaptation, and open-set calibration remain explicit implementation phases and must use real checkpoints and annotations.
