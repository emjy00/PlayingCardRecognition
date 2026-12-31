"""Download and audit a fixed subset of the CC0 synthetic playing cards test split."""
import csv
import hashlib
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
import cv2
from collect_dataset import DATA, DECK, FIELDS

REPO = "TeogopK/Playing-Cards-Object-Detection"
REV = "6da007263c51cf5a44a3c06ea840030ff72ce678"
BASE = f"https://raw.githubusercontent.com/{REPO}/{REV}/data/synthetic_dataset"
ROOT = DATA / "public"
COUNT = 200


def fetch(url, path):
    if path.is_file() and path.stat().st_size:
        return
    for i in range(5):
        try:
            res = requests.get(url, timeout=25)
            res.raise_for_status()
            path.write_bytes(res.content)
            return
        except requests.RequestException:
            if i == 4:
                raise
            time.sleep(2**i)


def download():
    for sub in ["labels", "images"]:
        (ROOT/sub).mkdir(parents=True, exist_ok=True)
    fetch(BASE+"/data.yaml", ROOT/"data.yaml")
    index = ROOT/"index.json"
    if not index.exists():
        url = f"https://api.github.com/repos/{REPO}/contents/data/synthetic_dataset/test/images?ref={REV}"
        res = requests.get(url, timeout=40)
        res.raise_for_status()
        pool = sorted(x["name"] for x in res.json() if x["name"].endswith(".jpg"))
        index.write_text(json.dumps(random.Random(42).sample(pool, COUNT), indent=2))
    def pair(name):
        if not re.fullmatch(r"[\w.-]+\.jpg", name):
            raise ValueError(name)
        for file in ["labels/"+name[:-4]+".txt", "images/"+name]:
            fetch(BASE+"/test/"+file, ROOT/file)
    with ThreadPoolExecutor(8) as workers:
        for i, _ in enumerate(workers.map(pair, json.loads(index.read_text())), 1):
            if i % 25 == 0:
                print(i, flush=True)


class PublicCards:
    def __init__(self):
        self.root = ROOT
        self.csv = ROOT/"index.json"
        self.version = self.csv.read_bytes()
        names = json.loads(self.version)
        classes = re.findall(r'"([A-Za-z0-9]+)"', (ROOT/"data.yaml").read_text().upper())
        if len(classes) != 52 or set(classes) != set(DECK) or len(names) != COUNT:
            raise ValueError("Unexpected public dataset size or class order")
        self.rows, self.plan, self.issues = [], [], []
        seen = set()
        coverage = set()
        for i, name in enumerate(names, 1):
            if not re.fullmatch(r"[\w.-]+\.jpg", name):
                raise ValueError(name)
            path = ROOT/"images"/name
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen or cv2.imread(str(path)) is None:
                raise ValueError(f"Duplicate or unreadable: {name}")
            seen.add(digest)
            cards = set()
            for line in (ROOT/"labels"/(name[:-4]+".txt")).read_text().splitlines():
                idx, x, y, w, h = line.split()
                if not 0 <= int(idx) < 52 or not all(0 <= float(v) <= 1 for v in (x,y,w,h)) or min(float(w),float(h)) <= 0:
                    raise ValueError(f"Invalid label: {name}")
                cards.add(classes[int(idx)])
            if not cards:
                raise ValueError(f"No labels: {name}")
            coverage.update(cards)
            self.plan.append(dict(scene=f"{len(cards)} cards"))
            self.rows.append(dict(filename=name, image_id=f"public_{i:03}", arrangement_id=i,
                                  ground_truth=json.dumps(sorted(cards)), sha256=digest,
                                  **dict.fromkeys(FIELDS, "synthetic")))
        if coverage != set(DECK):
            raise ValueError("Missing classes: " + str(set(DECK)-coverage))


if __name__ == "__main__":
    from collections import Counter
    download()
    ds = PublicCards()
    with (ROOT/"annotations.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ds.rows[0]))
        writer.writeheader()
        writer.writerows(ds.rows)
    print("All 52 identities represented.", Counter(p["scene"] for p in ds.plan))
