"""CPU detection jobs. Only a generated, local detection config is passed to YOLO."""
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

from dataset_library import DECK, LIBRARY, image_at, import_folder, key, save_json
from privacy import redact


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def load_model(folder=None):
    if not folder:
        from engine import load
        return load()
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel

    info = read(folder / "model.json")
    file = folder / "weights.pt"
    if hashlib.sha256(file.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError("Saved model failed its integrity check.")
    names = info["names"]
    yolo = YOLO("yolo11n.yaml")
    net = DetectionModel(yolo.model.yaml, nc=len(names), verbose=False)
    weights = torch.load(file, map_location="cpu", weights_only=True)
    # A transferred YOLO11 head can retain the source model's hidden width.
    width = weights[f"model.{len(net.model)-1}.cv3.0.2.weight"].shape[1]
    if width != net.model[-1].cv3[0][-1].in_channels:
        net.load(DetectionModel(yolo.model.yaml, nc=width, verbose=False), verbose=False)
    net.load_state_dict(weights)
    net.names = dict(enumerate(names))
    net.args = yolo.model.args
    net.task = "detect"
    yolo.model = net.eval()
    yolo.ckpt = {"epoch": -1}
    return yolo


def train(folder, info, base, work, output, epochs, size, notify):
    import torch
    from ultralytics import YOLO
    from ultralytics.utils import YAML

    items = [r for r in info["items"] if r["boxes"] is not None and r["split"] != "test"]
    counts = Counter(r["split"] for r in items)
    if not counts["train"] or not counts["val"]:
        raise ValueError("Training needs box annotations in both train and validation splits.")
    if not any(r["boxes"] and r["split"] == "train" for r in items):
        raise ValueError("At least one training image must contain a labeled box.")
    vocabulary = set(info["counts"])
    names = sorted(DECK) if vocabulary.issubset(DECK) else sorted(vocabulary)
    ids = {name: i for i, name in enumerate(names)}
    notify("Preparing training and validation images")
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            (work / kind / split).mkdir(parents=True)
    for r in items:
        target = work / "images" / r["split"] / r["file"]
        shutil.copyfile(folder / r["file"], target)
        lines = [" ".join(map(str, [ids[b[0]], *b[1:]])) for b in r["boxes"]]
        (work / "labels" / r["split"] / target.with_suffix(".txt").name).write_text(
            "\n".join(lines), encoding="utf8")
    config = work / "data.yaml"
    YAML.save(str(config), dict(train="images/train", val="images/val", names=names))
    if base == "scratch":
        model = YOLO("yolo11n.yaml")
    else:
        model = load_model(base)
    model.add_callback("on_train_epoch_start", lambda trainer:
                       notify(f"Training epoch {trainer.epoch+1} of {epochs}"))
    model.train(data=str(config), project=str(work), name="run", epochs=epochs, imgsz=size,
                batch=min(8, counts["train"]), device="cpu", workers=0, plots=False,
                amp=False, verbose=False, save=True, pretrained=base != "scratch", seed=42)
    if not model.trainer.best.is_file():
        raise ValueError("Training did not produce a best checkpoint.")
    # Save tensors only. Drop trainer state, absolute paths, optimizer and third-party metadata.
    output.mkdir(parents=True)
    file = output / "weights.pt"
    torch.save(model.model.float().cpu().state_dict(), file)
    stats = {k: float(v) for k, v in model.metrics.results_dict.items() if k.startswith("metrics/")}
    save_json(output / "model.json", dict(names=names, dataset=folder.name, epochs=epochs,
              size=size, counts=counts, metrics=stats, sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
    load_model(output)


def overlap(a, b):
    x, y, w, h = a[1:5]
    u, v, s, t = b[1:5]
    width = max(0, min(x+w/2, u+s/2) - max(x-w/2, u-s/2))
    height = max(0, min(y+h/2, v+t/2) - max(y-h/2, v-t/2))
    area = width * height
    return area / (w*h + s*t - area) if area else 0


def score(truth, predictions):
    if truth["boxes"] is None:
        wanted, found = set(truth["labels"]), {p[0] for p in predictions}
        return len(wanted & found), len(found - wanted), len(wanted - found)
    remaining = truth["boxes"].copy()
    hits = 0
    for pred in sorted(predictions, key=lambda p: -p[-1]):
        matches = [(overlap(pred, b), i) for i, b in enumerate(remaining) if b[0] == pred[0]]
        iou, i = max(matches, default=(0, -1))
        if iou >= 0.5:
            hits += 1
            remaining.pop(i)
    return hits, len(predictions)-hits, len(remaining)


def evaluate(folder, info, base, split, size, notify):
    model = load_model(base)
    names = {v.upper() if v.upper() in DECK else v for v in model.names.values()}
    items = [r for r in info["items"] if split == "all" or r["split"] == split]
    if not items:
        raise ValueError("No images in this split.")
    if any(set(r["labels"] or []) - names for r in items):
        raise ValueError("Model and dataset labels differ. Check class names or choose a matching model.")
    totals = Counter()
    records = []
    for i, row in enumerate(items, 1):
        notify(f"Evaluating image {i} of {len(items)}")
        frame = image_at(folder / row["file"])
        if frame is None:
            raise ValueError("Managed image missing or unreadable.")
        result = model.predict(frame, imgsz=size, conf=.5, device="cpu", verbose=False)[0]
        preds = []
        for obj in result.boxes:
            name = model.names[int(obj.cls.item())]
            preds.append([name.upper() if name.upper() in DECK else name,
                          *obj.xywhn[0].tolist(), obj.conf.item()])
        record = dict(file=row["file"], predictions=preds)
        if row["labels"] is not None:
            tp, fp, fn = score(row, preds)
            totals.update(tp=tp, fp=fp, fn=fn, labeled=1, exact=int(fp+fn == 0))
            record.update(tp=tp, fp=fp, fn=fn)
        records.append(record)
    tp, fp, fn = (totals[k] for k in ("tp", "fp", "fn"))
    return dict(model=base.name if base else "original", split=split, size=size,
                precision=tp/max(1, tp+fp), recall=tp/max(1, tp+fn),
                f1=2*tp/max(1, 2*tp+fp+fn), counts=totals, records=records)


def message(**data):
    print("CARDLAB " + json.dumps(data), flush=True)


def main():
    req = json.loads(sys.stdin.readline())
    work = Path.cwd()
    output = Path(req["staging"]) / "new"
    os.environ.update(YOLO_CONFIG_DIR=str(work / "config"), MPLCONFIGDIR=str(work / "mpl"),
                      OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    def notify(text):
        message(status=redact(text))
    job = req["job"]
    library = LIBRARY / "datasets"
    models = LIBRARY / "models"
    run = key()
    if job == "import":
        import_folder(Path(req["source"]), output, req["preserve"], req["percent"], notify)
        library.mkdir(exist_ok=True, parents=True)
        output.rename(library / run)
    else:
        folder = library / req["dataset"]
        info = read(folder / "dataset.json")
        base = models / req["model"] if req["model"] else None
        if job == "train":
            train(folder, info, "scratch" if req["scratch"] else base, work,
                  output, req["epochs"], req["size"], notify)
            models.mkdir(exist_ok=True, parents=True)
            output.rename(models / run)
        elif job == "evaluate":
            report = evaluate(folder, info, base, req["split"], req["size"], notify)
            save_json(folder / "evaluation.json", report)
        else:
            raise ValueError("Unknown job")
    message(done=run)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        message(error=redact(exc)[:500] or type(exc).__name__)
        sys.exit(1)
