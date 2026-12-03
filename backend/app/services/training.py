from pathlib import Path
from typing import Any

import yaml

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DATASET_YAML_NAMES = ("data.yaml", "data.yml", "dataset.yaml", "dataset.yml")


def find_yolo_dataset_yaml(root: Path) -> Path:
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root}")

    for name in DATASET_YAML_NAMES:
        candidate = root / name
        if candidate.is_file():
            return candidate.resolve()

    candidates = sorted(
        path.resolve()
        for path in root.rglob("*")
        if path.is_file() and path.name.lower() in DATASET_YAML_NAMES
    )
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise ValueError(
            "Multiple YOLO dataset configs found. Put a single data.yaml at the dataset root."
        )
    raise ValueError(
        "YOLO dataset config not found. Expected data.yaml (or dataset.yaml) "
        "in the imported dataset directory."
    )


def _label_directory(image_directory: Path, dataset_root: Path) -> Path:
    if image_directory.name.lower() == "images":
        return image_directory.parent / "labels"
    if image_directory.parent.name.lower() == "images":
        return image_directory.parent.parent / "labels" / image_directory.name
    return dataset_root / "labels" / image_directory.name


def _class_names(config: dict[str, Any]) -> list[str]:
    names = config.get("names")
    if isinstance(names, dict):
        try:
            indexed_names = sorted((int(index), str(name)) for index, name in names.items())
        except (TypeError, ValueError) as exc:
            raise ValueError("Dataset YAML class-name mapping must use integer class IDs.") from exc
        if [index for index, _ in indexed_names] != list(range(len(indexed_names))):
            raise ValueError("Dataset YAML class IDs must be contiguous and start at 0.")
        class_names = [name for _, name in indexed_names]
    elif isinstance(names, list):
        class_names = [str(name) for name in names]
    else:
        raise ValueError("Dataset YAML must define class names as a list or indexed mapping.")

    if not class_names or any(not name.strip() for name in class_names):
        raise ValueError("Dataset YAML must define at least one non-empty class name.")
    if len(set(class_names)) != len(class_names):
        raise ValueError("Dataset YAML class names must be unique.")

    if config.get("nc") is not None:
        try:
            class_count = float(config["nc"])
        except (TypeError, ValueError) as exc:
            raise ValueError("Dataset YAML nc must be an integer.") from exc
        if not class_count.is_integer() or int(class_count) != len(class_names):
            raise ValueError("Dataset YAML nc does not match the number of class names.")
    return class_names


def validate_yolo_dataset(yaml_path: Path) -> dict[str, Any]:
    if not yaml_path.is_file():
        raise ValueError(f"Dataset YAML does not exist: {yaml_path}")
    try:
        config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"Could not read dataset YAML: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError("Dataset YAML must contain a mapping.")

    class_names = _class_names(config)
    configured_root = config.get("path")
    dataset_root = Path(configured_root) if configured_root else yaml_path.parent
    if not dataset_root.is_absolute():
        dataset_root = yaml_path.parent / dataset_root
    dataset_root = dataset_root.resolve()

    configured_splits = ("train", "val", "test")
    split_paths: dict[str, str | list[str]] = {}
    for split in configured_splits:
        value = config.get(split)
        if split in {"train", "val"} and not value:
            raise ValueError(f"Dataset YAML must define a '{split}' split.")
        if not value:
            continue
        values = value if isinstance(value, list) else [value]
        if not values:
            raise ValueError(f"Dataset YAML '{split}' split must not be empty.")
        resolved_paths = []
        for item in values:
            split_path = Path(str(item))
            if not split_path.is_absolute():
                split_path = dataset_root / split_path
            split_path = split_path.resolve()
            if not split_path.exists():
                raise ValueError(f"Dataset {split} path does not exist: {split_path}")
            resolved_paths.append(str(split_path))
        split_paths[split] = resolved_paths[0] if len(resolved_paths) == 1 else resolved_paths

    split_counts: dict[str, dict[str, int]] = {}
    for split in configured_splits:
        if split not in split_paths:
            continue
        split_value = split_paths[split]
        split_paths_list = split_value if isinstance(split_value, list) else [split_value]
        image_count = 0
        annotation_count = 0
        for split_path_value in split_paths_list:
            split_path = Path(split_path_value)
            if not split_path.is_dir():
                raise ValueError(
                    f"YOLO {split} split must resolve to an image directory: {split_path}"
                )
            labels_root = _label_directory(split_path, dataset_root)
            image_files = [
                path for path in split_path.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            ]
            if not image_files:
                raise ValueError(f"YOLO {split} split contains no supported images: {split_path}")

            expected_labels = {
                path.relative_to(split_path).with_suffix(".txt").as_posix()
                for path in image_files
            }
            label_files = (
                [path for path in labels_root.rglob("*.txt") if path.is_file()]
                if labels_root.is_dir() else []
            )
            actual_labels = {
                path.relative_to(labels_root).as_posix(): path
                for path in label_files
            }
            missing_labels = sorted(expected_labels - actual_labels.keys())
            extra_labels = sorted(actual_labels.keys() - expected_labels)
            if missing_labels or extra_labels:
                details = []
                if missing_labels:
                    details.append(f"{len(missing_labels)} images lack labels (e.g. {missing_labels[0]})")
                if extra_labels:
                    details.append(f"{len(extra_labels)} labels lack images (e.g. {extra_labels[0]})")
                raise ValueError(
                    f"YOLO {split} split has no matching image/label pair for all files: "
                    f"{'; '.join(details)}."
                )

            image_count += len(image_files)
            annotation_count += len(label_files)
        split_counts[split] = {"images": image_count, "annotations": annotation_count}

    return {
        "path": str(dataset_root),
        "train": split_paths["train"],
        "val": split_paths["val"],
        "classes": class_names,
        "nc": len(class_names),
        "split_counts": split_counts,
        **({"test": split_paths["test"]} if "test" in split_paths else {}),
    }


def training_data_yaml(root: Path) -> tuple[Path, dict[str, Any]]:
    yaml_path = find_yolo_dataset_yaml(root)
    return yaml_path, validate_yolo_dataset(yaml_path)


def write_training_data_yaml(yaml_path: Path, destination: Path) -> Path:
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    dataset_root = Path(config.get("path") or yaml_path.parent)
    if not dataset_root.is_absolute():
        dataset_root = yaml_path.parent / dataset_root
    dataset_root = dataset_root.resolve()
    config["path"] = str(dataset_root)
    for split in ("train", "val", "test"):
        value = config.get(split)
        if not value:
            continue
        values = value if isinstance(value, list) else [value]
        resolved = [
            str((dataset_root / item).resolve()) if not Path(item).is_absolute()
            else str(Path(item).resolve())
            for item in values
        ]
        config[split] = resolved if isinstance(value, list) else resolved[0]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return destination


def yolo_class_distribution(info: dict[str, Any]) -> dict[str, int]:
    class_names = info["classes"]
    distribution = {name: 0 for name in class_names}
    for split in ("train", "val", "test"):
        split_value = info.get(split)
        if not split_value:
            continue
        split_paths = split_value if isinstance(split_value, list) else [split_value]
        for split_path_value in split_paths:
            split_path = Path(split_path_value)
            labels_root = _label_directory(split_path, Path(info["path"]))
            for label_path in labels_root.rglob("*.txt"):
                try:
                    lines = label_path.read_text(encoding="utf-8").splitlines()
                except (OSError, UnicodeError) as exc:
                    raise ValueError(f"Could not read YOLO label file {label_path}: {exc}") from exc
                for line_number, line in enumerate(lines, start=1):
                    fields = line.lstrip("\ufeff").split()
                    if not fields:
                        continue
                    try:
                        class_id = int(fields[0])
                    except ValueError as exc:
                        raise ValueError(
                            f"Invalid class ID in {label_path} on line {line_number}."
                        ) from exc
                    if not 0 <= class_id < len(class_names):
                        raise ValueError(
                            f"Class ID {class_id} in {label_path} on line {line_number} "
                            f"is outside the configured range 0-{len(class_names) - 1}."
                        )
                    distribution[class_names[class_id]] += 1
    return distribution
