import tempfile
import unittest
from pathlib import Path

import yaml

from app.services.training import (
    training_data_yaml,
    write_training_data_yaml,
    yolo_class_distribution,
)


class YoloDatasetConfigTests(unittest.TestCase):
    def test_valid_dataset_config_is_read_for_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for split in ("train", "val"):
                image_dir = root / "images" / split
                image_dir.mkdir(parents=True)
                (image_dir / "sample.jpg").write_bytes(b"image")
                label_dir = root / "labels" / split
                label_dir.mkdir(parents=True)
                (label_dir / "sample.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            config = root / "data.yaml"
            config.write_text(
                "path: .\ntrain: images/train\nval: images/val\nnc: 1\nnames: [knife]\n",
                encoding="utf-8",
            )

            yaml_path, result = training_data_yaml(root)

            self.assertEqual(yaml_path, config.resolve())
            self.assertEqual(result["classes"], ["knife"])
            self.assertEqual(result["nc"], 1)
            self.assertEqual(result["split_counts"]["train"], {"images": 1, "annotations": 1})
            self.assertEqual(yolo_class_distribution(result), {"knife": 2})
            self.assertEqual(yolo_class_distribution(result), {"knife": 2})

            normalized = write_training_data_yaml(config, root / "generated" / "training.yaml")
            normalized_config = yaml.safe_load(normalized.read_text(encoding="utf-8"))
            self.assertEqual(normalized_config["path"], str(root.resolve()))
            self.assertEqual(normalized_config["train"], result["train"])
            self.assertEqual(normalized_config["val"], result["val"])

    def test_split_directories_with_nested_images_and_labels_are_supported(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for split in ("train", "valid"):
                image_dir = root / split / "images"
                image_dir.mkdir(parents=True)
                (image_dir / "sample.jpg").write_bytes(b"image")
                label_dir = root / split / "labels"
                label_dir.mkdir()
                (label_dir / "sample.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            config = root / "data.yaml"
            config.write_text(
                "train: train/images\nval: valid/images\nnc: 1\nnames: [knife]\n",
                encoding="utf-8",
            )

            _, result = training_data_yaml(root)

            self.assertEqual(result["train"], str((root / "train" / "images").resolve()))
            self.assertEqual(result["val"], str((root / "valid" / "images").resolve()))

    def test_missing_validation_split_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train_dir = root / "images" / "train"
            train_dir.mkdir(parents=True)
            (train_dir / "sample.jpg").write_bytes(b"image")
            label_dir = root / "labels" / "train"
            label_dir.mkdir(parents=True)
            (label_dir / "sample.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            config = root / "data.yaml"
            config.write_text("train: images/train\nnames: [knife]\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "val"):
                training_data_yaml(root)

    def test_unannotated_split_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for split in ("train", "val"):
                image_dir = root / "images" / split
                image_dir.mkdir(parents=True)
                (image_dir / "sample.jpg").write_bytes(b"image")
            label_dir = root / "labels" / "train"
            label_dir.mkdir(parents=True)
            (label_dir / "sample.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            config = root / "data.yaml"
            config.write_text(
                "path: .\ntrain: images/train\nval: images/val\nnc: 1\nnames: [knife]\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "val split has no matching"):
                training_data_yaml(root)

    def test_extra_annotation_without_matching_image_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for split in ("train", "val"):
                image_dir = root / "images" / split
                image_dir.mkdir(parents=True)
                (image_dir / "sample.jpg").write_bytes(b"image")
                label_dir = root / "labels" / split
                label_dir.mkdir(parents=True)
                (label_dir / "sample.txt").write_text(
                    "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
                )
            (root / "labels" / "val" / "orphan.txt").write_text(
                "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
            )
            config = root / "data.yaml"
            config.write_text(
                "train: images/train\nval: images/val\nnc: 1\nnames: [knife]\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "labels lack images"):
                training_data_yaml(root)

    def test_dataset_yaml_is_detected_in_one_nested_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset_root = root / "export"
            for split in ("train", "val"):
                image_dir = dataset_root / "images" / split
                image_dir.mkdir(parents=True)
                (image_dir / "sample.jpg").write_bytes(b"image")
                label_dir = dataset_root / "labels" / split
                label_dir.mkdir(parents=True)
                (label_dir / "sample.txt").write_text(
                    "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
                )
            config = dataset_root / "data.yaml"
            config.write_text(
                "train: images/train\nval: images/val\nnc: 1\nnames: [knife]\n",
                encoding="utf-8",
            )

            yaml_path, result = training_data_yaml(root)

            self.assertEqual(yaml_path, config.resolve())
            self.assertEqual(result["nc"], 1)


if __name__ == "__main__":
    unittest.main()
