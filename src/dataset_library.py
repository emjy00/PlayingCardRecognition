"""Import local image folders without executing dataset configs or changing originals."""
import csv
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from collect_dataset import DECK
from privacy import redact
from workspace import ROOT

LIBRARY = ROOT / "library"
IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS = {"train": "train", "training": "train", "val": "val", "valid": "val",
          "validation": "val", "test": "test"}


def key():
    return datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6]


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def image_at(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def label_name(value):
    name = str(value).strip()
    if not name or len(name) > 80 or redact(name) != name or not name.isprintable():
        raise ValueError("Use short class names without personal information.")
    return name.upper() if name.upper() in DECK else name


def class_names(folder):
    configs = [p for p in folder.iterdir() if p.suffix.lower() in (".yaml", ".yml") and p.is_file()]
    configs.sort(key=lambda p: (p.stem not in ("data", "dataset"), p.name))
    if configs:
        from ultralytics.utils import YAML
        # Read names only. Never pass external YAML, paths or download commands to YOLO.
        names = YAML.load(str(configs[0])).get("names", [])
        if isinstance(names, dict):
            names = [names.get(i, names.get(str(i))) for i in range(len(names))]
        if not isinstance(names, list) or None in names:
            raise ValueError("Expected a list or numbered mapping of class names.")
    elif (folder / "classes.txt").is_file():
        names = (folder / "classes.txt").read_text(encoding="utf-8-sig").splitlines()
    else:
        return []
    names = [label_name(n) for n in names]
    if len(set(names)) != len(names):
        raise ValueError("Class names must be unique.")
    return names


def annotations(folder):
    result = defaultdict(list)
    for name in ("annotations.csv", "_annotations.csv"):
        path = folder / name
        if path.is_file():
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                fields = set(reader.fieldnames or [])
                if "filename" not in fields or not fields.intersection({"ground_truth", "class", "label"}):
                    raise ValueError("Expected filename and ground_truth, class or label in the CSV.")
                for row in reader:
                    result[row["filename"].replace("\\", "/")].append(row)
            break
    return result


def box(name, x, y, w, h):
    if not (0 < w <= 1 and 0 < h <= 1 and w/2-.001 <= x <= 1-w/2+.001
            and h/2-.001 <= y <= 1-h/2+.001):
        raise ValueError("Invalid bounding box. Check normalized coordinates and image dimensions.")
    return [name, x, y, w, h]


def read_labels(path, relative, names, records, shape):
    parts = list(relative.parts)
    for i, part in enumerate(parts[:-1]):
        if part.lower() == "images":
            parts[i] = "labels"
    root = path.parents[len(parts)-1]
    candidates = [(root / Path(*parts)).with_suffix(".txt"), path.with_suffix(".txt")]
    for txt in candidates:
        if txt.is_file() and txt.name != "classes.txt":
            boxes = []
            for line in txt.read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                fields = line.split()
                if len(fields) != 5:
                    raise ValueError("Expected YOLO detection labels with five values per box.")
                idx = int(fields[0])
                if idx < 0 or (names and idx >= len(names)):
                    raise ValueError("Class index outside the class list.")
                boxes.append(box(names[idx] if names else f"class_{idx}", *map(float, fields[1:])))
            return "YOLO", boxes, [b[0] for b in boxes], None
    if records:
        labels, boxes = [], []
        for r in records:
            if "ground_truth" in r:
                values = json.loads(r["ground_truth"])
                if not isinstance(values, list):
                    raise ValueError("Expected a JSON list in ground_truth.")
                labels.extend(label_name(v) for v in values)
            else:
                name = label_name(r.get("class") or r["label"])
                labels.append(name)
                if "xmin" in r:
                    h, w = shape[:2]
                    x1, y1, x2, y2 = (float(r[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
                    boxes.append(box(name, (x1+x2)/(2*w), (y1+y2)/(2*h), (x2-x1)/w, (y2-y1)/h))
        return "CSV", boxes or None, labels, records[0].get("arrangement_id")
    if path.parent.name.upper() in DECK or path.parent.name in names:
        return "Folder", None, [label_name(path.parent.name)], None
    return "Unlabeled", None, None, None


def assign_splits(items, preserve, train_percent):
    """Keep copies of a frame and known arrangements together."""
    groups = defaultdict(list)
    for item in items:
        groups[item["group"]].append(item)
    sizes = {"train": 0, "val": 0, "test": 0}
    pending = []
    for group in groups.values():
        existing = {r["split"] for r in group if r["split"]} if preserve else set()
        if len(existing) > 1:
            raise ValueError("One arrangement spans multiple splits. Choose automatic splitting.")
        if existing:
            split = existing.pop()
            for row in group:
                row["split"] = split
            sizes[split] += 1
        else:
            pending.append(group)
    random.Random(42).shuffle(pending)
    n = len(groups)
    train = max(1, min(round(n * train_percent / 100), n-2))
    val = (n-train+1)//2
    targets = {"train": train, "val": val, "test": n-train-val}
    for group in pending:
        split = max(sizes, key=lambda s: targets[s]-sizes[s])
        sizes[split] += 1
        for row in group:
            row["split"] = split


def import_folder(source, dest, preserve=True, train_percent=80, notify=lambda s: None):
    source = source.resolve()
    if source == LIBRARY or LIBRARY in source.parents or source in LIBRARY.parents:
        raise ValueError("Select a dataset folder separate from CardLab’s managed library.")
    if not 50 <= train_percent <= 90:
        raise ValueError("Training share must be 50–90%.")
    paths = []
    for parent, dirs, files in os.walk(source):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not (Path(parent)/d).is_junction())
        paths.extend(Path(parent)/f for f in sorted(files)
                     if Path(f).suffix.lower() in IMAGES and not (Path(parent)/f).is_symlink())
    if not paths:
        raise ValueError("No supported images found in this folder.")
    names = class_names(source)
    tables = {source: annotations(source)}
    dest.mkdir(parents=True)
    items, seen = [], {}
    skipped = Counter()
    for i, path in enumerate(paths, 1):
        if i == 1 or i % 25 == 0:
            notify(f"Reading image {i} of {len(paths)}")
        rel = path.relative_to(source)
        try:
            image = image_at(path)
        except (OSError, cv2.error):
            image = None
        if image is None or min(image.shape[:2]) < 10:
            skipped["unreadable or too small"] += 1
            continue
        records = None
        for parent in path.parents:
            if parent not in tables:
                tables[parent] = annotations(parent)
            table = tables[parent]
            records = table.get(path.relative_to(parent).as_posix()) or table.get(path.name)
            if records or parent == source:
                break
        try:
            fmt, boxes, labels, group = read_labels(path, rel, names, records, image.shape)
        except (KeyError, ValueError, TypeError, IndexError) as exc:
            raise ValueError(f"Check labels for image {i} ({redact(rel)}). {redact(exc)}") from None
        digest = hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest()
        split = next((SPLITS[p.lower()] for p in rel.parts[:-1] if p.lower() in SPLITS), None)
        if digest in seen:
            prev = seen[digest]
            if (prev["labels"], prev["boxes"]) != (labels, boxes):
                raise ValueError(f"Image {i} duplicates an image with different labels.")
            if preserve and split and prev["split"] and split != prev["split"]:
                raise ValueError("Identical images cross splits. Use automatic splitting to deduplicate.")
            prev["split"] = prev["split"] or split
            skipped["duplicates"] += 1
            continue
        filename = f"{len(items)+1:07d}.png"
        ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 2])
        if not ok:
            raise ValueError(f"Cannot convert image {i}.")
        encoded.tofile(dest / filename)
        entry = dict(file=filename, format=fmt, boxes=boxes, labels=labels, split=split,
                     group=hashlib.sha256(str(group).encode()).hexdigest() if group else digest)
        seen[digest] = entry
        items.append(entry)
    if not items:
        raise ValueError("No usable images. Check image dimensions and encoding.")
    assign_splits(items, preserve, train_percent)
    for item in items:
        del item["group"]
    counts = Counter(name for r in items for name in r["labels"] or [])
    info = dict(items=items, counts=counts, skipped=skipped, formats=Counter(r["format"] for r in items))
    save_json(dest / "dataset.json", info)
    return info
