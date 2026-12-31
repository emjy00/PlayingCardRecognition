"""Folder import, partitioning and scoring use disposable fixtures."""
import csv
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dataset_library import import_folder
from manager_jobs import score, train, evaluate, load_model


class ManagerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "source"
        self.dest = self.root / "copy"
        self.source.mkdir()

    def photo(self, relative, n):
        path = self.source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        image = np.full((64, 80, 3), n, np.uint8)
        cv2.rectangle(image, (20, 16), (60, 48), (125, 240, 100), -1)
        cv2.imencode(".png", image)[1].tofile(path)
        return path

    def yolo(self):
        (self.source/"data.yaml").write_text(
            "names: [as, 10h]\ntrain: /invalid\ndownload: ignored\n", encoding="utf8")
        for i, split in enumerate(["train", "train", "valid", "test"]):
            self.photo(f"{split}/images/{i}.png", i)
            folder = self.source/split/"labels"
            folder.mkdir(exist_ok=True)
            (folder/f"{i}.txt").write_text(f"{i%2} 0.5 0.5 0.5 0.5\n")

    def test_preserve_and_train(self):
        self.yolo()
        info = import_folder(self.source, self.dest)
        self.assertEqual(info["counts"], {"AS": 2, "10H": 2})
        self.assertEqual(Counter(r["split"] for r in info["items"]), dict(train=2, val=1, test=1))
        model = self.root / "trained"
        train(self.dest, info, "scratch", self.root/"work", model, 1, 128, lambda _: None)
        self.assertEqual(json.loads((model/"model.json").read_text())["counts"], {"train": 2, "val": 1})
        report = evaluate(self.dest, info, model, "test", 128, lambda _: None)
        self.assertEqual(report["counts"]["labeled"], 1)
        (model/"weights.pt").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "integrity"):
            load_model(model)

    def test_class_folders_unlabeled_duplicates_and_privacy(self):
        original = self.photo("AS/private-name-♥.png", 0)
        before = original.read_bytes()
        self.photo("AS/duplicate.png", 0)
        for i in range(1, 10):
            self.photo(f"misc/{i}.png", i)
        (self.source/"corrupt.jpg").write_bytes(b"invalid")
        info = import_folder(self.source, self.dest)
        self.assertEqual(original.read_bytes(), before)
        self.assertEqual(info["formats"], {"Folder": 1, "Unlabeled": 9})
        self.assertEqual(sum(info["skipped"].values()), 2)
        self.assertEqual(Counter(r["split"] for r in info["items"]), dict(train=8, val=1, test=1))
        self.assertNotIn("private", (self.dest/"dataset.json").read_text())
        with self.assertRaisesRegex(ValueError, "box annotations"):
            train(self.dest, info, "scratch", self.root/"work", self.root/"out", 1, 128, print)

    def test_csv_boxes(self):
        self.photo("images/one.png", 1)
        (self.source/"_annotations.csv").write_text(
            "filename,class,xmin,ymin,xmax,ymax\none.png,KH,20,16,60,48\n")
        row, = import_folder(self.source, self.dest)["items"]
        self.assertEqual(row["boxes"], [["KH", .5, .5, .5, .5]])

    def test_arrangements_stay_together(self):
        with (self.source/"annotations.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["filename", "ground_truth", "arrangement_id"])
            for i in range(12):
                path = self.photo(f"images/{i}.png", i)
                writer.writerow([path.name, json.dumps(["AS"]), i//2])
        data = import_folder(self.source, self.dest)
        self.assertEqual(Counter(r["split"] for r in data["items"]), dict(train=8, val=2, test=2))
        self.assertTrue(all(r["boxes"] is None and r["labels"] == ["AS"] for r in data["items"]))

    def test_invalid_labels_and_duplicate_leakage(self):
        self.yolo()
        bad = self.source/"train/labels/1.txt"
        bad.write_text("0 .5 .5 nan .4")
        with self.assertRaisesRegex(ValueError, "bounding box"):
            import_folder(self.source, self.dest)
        bad.write_text("1 .5 .5 .5 .5")
        self.photo("test/images/3.png", 1)
        with self.assertRaisesRegex(ValueError, "cross splits"):
            import_folder(self.source, self.root/"other")
        info = import_folder(self.source, self.root/"dedup", preserve=False)
        self.assertEqual(len(info["items"]), 3)
        self.assertEqual({r["split"] for r in info["items"]}, {"train", "val", "test"})

    def test_scoring(self):
        target = ["AS", .5, .5, .2, .2]
        predictions = [target+[.95], target+[.8], ["KH", .5, .5, .2, .2, .7]]
        self.assertEqual(score(dict(boxes=[target]), predictions), (1, 2, 0))
        self.assertEqual(score(dict(boxes=None, labels=["AS", "2H"]), predictions), (1, 1, 1))
        self.assertEqual(score(dict(boxes=[target]), [["AS", .1, .1, .1, .1, .8]]), (0, 1, 1))
