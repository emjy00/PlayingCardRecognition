"""Run a matched comparison on a reviewed split."""
import argparse
import hashlib
import csv
import json
import platform
from html import escape
from datetime import datetime
from importlib.metadata import version
from statistics import median
from time import perf_counter

import cv2
import numpy as np
from collect_dataset import Dataset, TARGETS, pending, covered, FIELDS
from engine import ROOT, DIGEST, load, recognize


def metrics(rows):
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    return dict(frames=len(rows), precision=tp/max(1, tp+fp), recall=tp/max(1, tp+fn),
                f1=2*tp/max(1, 2*tp+fp+fn), exact=sum(r["exact"] for r in rows)/len(rows),
                median_ms=median(r["ms"] for r in rows),
                median_inference_ms=median(r["inference"] for r in rows),
                unknown=sum(r["unknown"] for r in rows), tp=tp, fp=fp, fn=fn)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(out, split, summary, frames):
    """Keep the report local and link original captures without duplicating them."""
    parts = [f"""<!doctype html><meta charset="utf-8">
    <title>CardLab · {split}</title>
    <style>
    body{{max-width:1050px;margin:50px auto;font:16px Segoe UI,sans-serif;color:#18293d}}
    table{{width:100%;border-collapse:collapse}} th,td{{text-align:left;padding:9px;border-bottom:1px solid #dde3ea}}
    h2{{margin-top:38px}} a{{color:#087d69}} img{{max-width:100%}}
    </style><h1>CardLab · {split.title()} comparison</h1>
    <p>{summary[0]['frames']} images per run · CPU inference · one standard deck</p>
    {"<p>Synthetic benchmark. Training overlap unknown. Do not interpret as webcam accuracy.</p>" if split == "public" else ""}
    <img src="comparison.png" alt="Comparison of F1, exact match and processing time">
    <table><tr><th>Pipeline</th><th>Input</th><th>Precision</th><th>Recall</th>
    <th>F1</th><th>Exact set</th><th>Median</th></tr>"""]
    for row in summary:
        parts.append("<tr><td>{mode}</td><td>{size}</td><td>{precision:.2%}</td>"
                     "<td>{recall:.2%}</td><td>{f1:.2%}</td><td>{exact:.2%}</td>"
                     "<td>{median_ms:.2f} ms</td></tr>".format(**row))
    parts.append("</table><h2>Hybrid compared with direct YOLO</h2>"
                 "<p>At 640 px Hybrid combines the full frame, a rotated view, ink color and corrected crops. "
                 "Scores reflect multiple passes and a three-identity cap. At 320 px Hybrid uses crops only.</p>")
    for i in range(0, len(summary), 2):
        direct, hybrid = summary[i:i+2]
        delta = (hybrid["exact"]-direct["exact"])*100
        cost = hybrid["median_ms"]-direct["median_ms"]
        parts.append(f"<p>At {direct['size']} px, Hybrid changed exact-set accuracy by "
                     f"{delta:+.2f} percentage points and median latency by {cost:+.2f} ms "
                     "relative to Baseline.</p>")
    parts.append('<p><a href="settings.json">Settings</a> · <a href="breakdown.csv">By condition</a>'
                 ' · <a href="frames.csv">All predictions</a></p><h2>Review errors</h2>')
    errors = [r for r in frames if not r["exact"] or r["unknown"]]
    if not errors:
        parts.append("<p>No identity errors or unknown candidates.</p>")
    for r in errors:
        source = f"../../data/{split}/images/" + escape(r["filename"])
        parts.append(f"""<p><a href="{source}">{escape(r['image_id'])}</a> · {r['mode']} {r['size']}
            · {escape(r['condition'])} · missed {r['missed'] or '—'}
            · extra {r['extra'] or '—'} · unknown {r['unknown']}</p>""")
    (out / "report.html").write_text("\n".join(parts), encoding="utf-8")


def evaluate(split, settings, notify=print, cancelled=lambda: False, sizes=(640,), allow_partial=False):
    if split == "public":
        from public_cards import PublicCards, REV
        ds = PublicCards()
    else:
        ds = Dataset(split, inspect=True)
    if ds.issues:
        raise ValueError("\n".join(ds.issues[:5]))
    if split != "public" and (not ds.rows or (len(ds.rows) != TARGETS[split] and not allow_partial) or any(map(pending, ds.rows))):
        raise ValueError(f"Capture and review all {TARGETS[split]} {split} frames first.")
    if split == "test" and len(ds.rows)==TARGETS[split] and len(covered(ds.rows)) != 52:
        raise ValueError("Test labels must cover the full deck.")
    model = load()
    summary, groups, frames = [], [], []
    out = ROOT / "results" / (split + datetime.now().strftime("_%Y%m%d_%H%M%S_%f"))
    meta = dict(split=split, settings=settings, sizes=sizes, hybrid="640 bounded fusion-v4 / 320 context-v2",
                threshold=settings.get("confidence", .5), fusion_candidate_threshold=min(.2,settings.get("confidence",.5)),
                checkpoint=DIGEST, cpu=platform.processor(),
                python=platform.python_version(), packages={p: version(p) for p in
                ["ultralytics", "torch", "torchvision", "numpy", "opencv-python"]})
    if split == "public":
        meta.update(source_revision=REV, synthetic=True, training_overlap="unknown")
    else:
        from research import machine, live_stats
        meta.update(system=machine(), live=live_stats(), partial=len(ds.rows)<TARGETS[split])
    hashes = {}
    for size in sizes:
        for mode in ("Baseline", "Hybrid"):
            tick = perf_counter()
            model.predict(np.zeros((size, size, 3), np.uint8), imgsz=size,
                          device="cpu", conf=settings.get("confidence", .5), verbose=False)
            warmup = (perf_counter()-tick)*1000
            batch = []
            for i, row in enumerate(ds.rows, 1):
                if cancelled():
                    return
                notify(f"{mode}  /  {size} px     ·     {i} of {len(ds.rows)}")
                tick = perf_counter()
                raw = (ds.root / "images" / row["filename"]).read_bytes()
                image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("Unreadable image: " + row["filename"])
                read_ms = (perf_counter()-tick)*1000
                digest = hashlib.sha256(raw).hexdigest()
                if hashes.setdefault(row["filename"],digest) != digest:
                    raise ValueError("A capture changed between runs. Repeat the comparison.")
                result = recognize(model, image, mode, size=size, render=False, **settings)
                truth = set(json.loads(row["ground_truth"]))
                found = set(result["cards"])
                scene = ds.plan[int(row["arrangement_id"])-1]["scene"]
                batch.append(dict(mode=mode, size=size, scene=scene, image_id=row["image_id"],
                    resolution=f"{image.shape[1]}x{image.shape[0]}", image_hash=digest,
                    filename=row["filename"], truth=row["ground_truth"],
                    predictions=json.dumps(result["cards"]), missed=" ".join(sorted(truth-found)),
                    extra=" ".join(sorted(found-truth)), exact=int(truth == found),
                    tp=len(found & truth), fp=len(found-truth), fn=len(truth-found),
                    unknown=result["unknown"], ms=result["ms"], inference=result["inference"], passes=result["passes"],
                    read_ms=read_ms, **{k: row[k] for k in FIELDS}))
            frames.extend(batch)
            summary.append(dict(mode=mode, size=size, warmup_ms=warmup, **metrics(batch)))
            for key in ("scene", *FIELDS):
                for value in sorted({r[key] for r in batch}):
                    groups.append(dict(mode=mode, size=size, field=key, value=value,
                                       **metrics([r for r in batch if r[key] == value])))
    if ds.csv.read_bytes() != ds.version:
        raise ValueError("Annotations changed during evaluation. Run again.")
    out.mkdir(parents=True)
    for name, data in (("summary", summary), ("breakdown", groups), ("frames", frames)):
        write_csv(out / (name + ".csv"), data)
    (out / "settings.json").write_text(json.dumps(meta, indent=2))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, key, title in zip(axes, ["f1", "exact", "median_ms"],
                              ["Micro F1", "Exact sets", "Median latency (ms)"]):
        bars = ax.bar([f"{r['mode']}\n{r['size']}" for r in summary],
                      [r[key] for r in summary], color=["#637bcc", "#15987e"]*len(sizes))
        ax.bar_label(bars, fmt="%.3f")
        ax.set_title(title)
        ax.set_ylim(0, 1.12 if key != "median_ms" else max(r[key] for r in summary)*1.2)
    fig.savefig(out / "comparison.png", dpi=150)
    plt.close(fig)
    write_report(out, split, summary, frames)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=[*TARGETS, "public"], required=True)
    parser.add_argument("--both", action="store_true", help="Include the 320 px comparison")
    args = parser.parse_args()
    print(evaluate(args.split, {}, sizes=(320,640) if args.both else (640,)).relative_to(ROOT))
