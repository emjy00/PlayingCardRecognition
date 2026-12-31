"""Collect human-labelled evaluation frames. Run with --status for a read-only audit."""

from __future__ import annotations

from privacy import redact
import argparse
import csv
import io
import json
import math
import os
import random
import tempfile
import time
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from classical_cv import open_camera


from workspace import ROOT
DATA = ROOT / "data"
TARGETS = {"pilot": 25, "test": 200}
SEED = 20261228
SHOTS = 5
DECK = [rank + suit for rank in "A 2 3 4 5 6 7 8 9 10 J Q K".split() for suit in "CDHS"]
FIELDS = ("condition", "lighting", "background", "camera_angle")
COLUMNS = ("image_id", "filename", "split", "session_id", "arrangement_id",
           "capture_number", "ground_truth", "card_count", *FIELDS, "captured_at")
WINDOW = "Playing cards | Evaluation collection"
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, MUTED, GREEN, AMBER = (245, 245, 245), (187, 183, 170), (149, 227, 95), (65, 192, 255)


# -------------------------- Reproducible plans --------------------------

def generate_plan(split):
    """Draw from the least-used identities first. Break ties with a local RNG."""
    rng = random.Random(SEED + int(split == "pilot"))
    scenes = [("single", 1, "standard"), ("two", 2, "standard"),
              ("three", 3, "standard")]
    challenges = [("challenging", n, name) for n, name in (
        (1, "low light"), (2, "uneven light or glare"),
        (3, "cluttered background"), (2, "mild partial occlusion"))]
    if split == "test":
        scenes = scenes * 10 + [scenes[2]] * 4 + challenges + [
            ("empty", 0, "plain surface"), ("empty", 0, "cluttered background")]
    else:
        scenes += [challenges[1], ("empty", 0, "plain surface")]

    counts = Counter()
    arrangements = []
    for number, (scene, size, setting) in enumerate(scenes, 1):
        cards = sorted(DECK, key=lambda c: (counts[c], rng.random()))[:size]
        counts.update(cards)
        arrangements.append({
            "id": number, "scene": scene, "setting": setting, "cards": cards,
            "variations": ["normal", "rotated cards" if size else "rotated view",
                           "oblique view", "changed distance", "shifted perspective"],
        })
    return {"split": split, "seed": SEED + int(split == "pilot"),
            "images_per_arrangement": SHOTS, "arrangements": arrangements}


def validate_cards(cards, count):
    if not isinstance(cards, list) or any(c not in DECK for c in cards):
        raise ValueError("Use standard labels such as AS, 2H, 10D and JC.")
    if len(set(cards)) != len(cards):
        raise ValueError("The same identity cannot appear twice.")
    if len(cards) != count:
        raise ValueError(f"This scene requires {count} cards.")


def card_text(cards):
    return "  ".join(cards) or "Empty scene"


def suggested_conditions(scene, number):
    """These are review prompts only. Never write them as facts on capture."""
    setting = scene["setting"]
    variation = scene["variations"][number - 1]
    condition = variation if scene["scene"] != "challenging" else f"{setting}, {variation}"
    lighting = setting if setting in ("low light", "uneven light or glare") else "normal"
    background = "cluttered" if setting == "cluttered background" else "plain"
    angle = ("normal", "normal", "oblique", "normal", "oblique")[number - 1]
    return dict(zip(FIELDS, (condition, lighting, background, angle)))


# ------------------------- Durable collection state -------------------------

def atomic_write(path, text):
    """Publish a complete CSV or JSON document, never a half-written update."""
    stream = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def csv_text(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def pending(row):
    return not all(row[f].strip() for f in FIELDS)


def image_id(split, number, shot):
    return f"{split}_{number:03d}_{shot:02d}"


def load_rows(root, split, plan):
    """Audit CSV against disk. Refuse to guess labels or silently skip lost files."""
    rows, issues = [], []
    path = root / "annotations.csv"
    seen, names, identities = set(), set(), {}
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f, strict=True)
            if reader.fieldnames != list(COLUMNS):
                issues.append("Unexpected annotations.csv header")
            else:
                for row in reader:
                    try:
                        if None in row or None in row.values():
                            raise ValueError("incorrect number of columns")
                        number = int(row["arrangement_id"])
                        shot = int(row["capture_number"])
                        if not (1 <= number <= len(plan) and 1 <= shot <= SHOTS):
                            raise ValueError("invalid arrangement or capture number")
                        key = image_id(split, number, shot)
                        name = row["filename"]
                        if row["image_id"] != key or row["split"] != split or not row["session_id"]:
                            raise ValueError("invalid image, split or session ID")
                        if name != Path(name).name or not name.startswith(key + "_") or not name.endswith(".png"):
                            raise ValueError("unexpected filename")
                        if key in seen or name in names:
                            raise ValueError("duplicate image ID or filename")
                        datetime.fromisoformat(row["captured_at"])
                        cards = json.loads(row["ground_truth"])
                        validate_cards(cards, len(plan[number - 1]["cards"]))
                        if len(cards) != int(row["card_count"]):
                            raise ValueError("card_count disagrees with ground_truth")
                        if number in identities and identities[number] != set(cards):
                            raise ValueError("different identities within one arrangement")
                        path_on_disk = root / "images" / name
                        if not path_on_disk.is_file() or not path_on_disk.stat().st_size:
                            raise ValueError(f"missing or empty image {name}")
                        identities[number] = set(cards)
                        seen.add(key)
                        names.add(name)
                        rows.append(row)
                    except (ValueError, TypeError) as error:
                        issues.append(f"CSV line {reader.line_num}: {error}")

    for image in sorted((root / "images").glob("*")):
        if image.suffix.lower() in (".png", ".jpg", ".jpeg") and image.name not in names:
            issues.append(f"Image without a valid annotation: {image.name}")
    return sorted(rows, key=lambda r: r["image_id"]), issues


def covered(rows):
    return {card for row in rows for card in json.loads(row["ground_truth"])}


def progress(split, rows):
    counts = Counter(int(r["arrangement_id"]) for r in rows if not pending(r))
    unfinished = [n for n in range(1, TARGETS[split] // SHOTS + 1) if counts[n] < SHOTS]
    return {
        "split": split, "target": TARGETS[split], "captured": len(rows),
        "remaining": TARGETS[split] - len(rows),
        "completed_arrangements": TARGETS[split] // SHOTS - len(unfinished),
        "next_arrangement": unfinished[0] if unfinished else None,
        "unique_classes": len(covered(rows)),
        "needs_review": [r["image_id"] for r in rows if pending(r)],
    }


def summary(split, rows, issues):
    state = progress(split, rows)
    missing = [c for c in DECK if c not in covered(rows)]
    sizes = Counter(int(r["card_count"]) for r in rows)
    conditions = Counter(r["condition"] if not pending(r) else "[pending review]" for r in rows)
    print(f"\n{split.upper()}  |  {len(rows)}/{TARGETS[split]} captured, {state['remaining']} remaining")
    print(f"Completed arrangements: {state['completed_arrangements']}/{TARGETS[split] // SHOTS}")
    print(f"Classes: {state['unique_classes']}/52   Missing: {' '.join(missing) or 'none'}")
    print("Scenes:", "  ".join(f"{n} cards: {sizes[n]}" for n in range(4)))
    print("Conditions:", dict(sorted(conditions.items())))
    print("Awaiting condition confirmation:", ", ".join(state["needs_review"]) or "none")
    print("File or annotation errors:", len(issues))
    for issue in issues:
        print(" -", issue)


class Dataset:
    """CSV is the source of truth. progress.json is a rebuildable summary."""

    def __init__(self, split, inspect=False):
        self.split = split
        self.root = DATA / split
        self.session = f"{split}_{uuid.uuid4().hex}"
        plan_file = self.root / "collection_plan.json"
        expected = generate_plan(split)
        plan = json.loads(plan_file.read_text(encoding="utf-8")) if plan_file.exists() else expected
        if plan != expected:
            raise ValueError(f"Unexpected collection plan in {plan_file}. Check it before collecting.")
        self.plan = plan["arrangements"]
        self.rows, self.issues = load_rows(self.root, split, self.plan)
        self.csv = self.root / "annotations.csv"
        self.version = self.csv.read_bytes() if self.csv.exists() else None
        if inspect or self.issues:
            return
        (self.root / "images").mkdir(parents=True, exist_ok=True)
        if not plan_file.exists():
            atomic_write(plan_file, json.dumps(plan, indent=2))
        if self.version is None:
            self.commit([])
        self.update_progress()

    def update_progress(self):
        atomic_write(self.root / "progress.json", json.dumps(progress(self.split, self.rows), indent=2))

    def commit(self, rows):
        # A stale window must never overwrite edits made by another session.
        if (self.csv.read_bytes() if self.csv.exists() else None) != self.version:
            raise RuntimeError("Annotations changed on disk. Reopen the collector.")
        rows = sorted(rows, key=lambda r: r["image_id"])
        text = csv_text(rows)
        atomic_write(self.csv, text)
        self.rows, self.version = rows, text.encode("utf-8")

    def group(self, number):
        return [r for r in self.rows if int(r["arrangement_id"]) == number]

    def capture(self, number, shot, cards, frame, retake=False, captured_at=None):
        """Keep the prior PNG until its replacement and revised CSV are durable."""
        if not 1 <= number <= len(self.plan):
            raise ValueError("Invalid arrangement number.")
        validate_cards(cards, len(self.plan[number - 1]["cards"]))
        group = self.group(number)
        if group and set(cards) != set(json.loads(group[0]["ground_truth"])):
            raise ValueError("Edit the entire arrangement before changing identities.")
        key = image_id(self.split, number, shot)
        old = next((r for r in group if r["image_id"] == key), None)
        if not 1 <= shot <= SHOTS or bool(old) != retake or (retake and old != group[-1]):
            raise ValueError("Invalid capture or replacement slot.")
        filename = f"{key}_{uuid.uuid4().hex[:12]}.png"
        path = self.root / "images" / filename
        row = dict(image_id=key, filename=filename, split=self.split, session_id=self.session,
                   arrangement_id=str(number), capture_number=str(shot),
                   ground_truth=json.dumps(cards), card_count=str(len(cards)),
                   captured_at=(captured_at or datetime.now().astimezone()).isoformat(),
                   **dict.fromkeys(FIELDS, ""))
        # Encode the raw camera array. Never save the resized preview or its text.
        ok, png = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 2])
        if not ok:
            raise OSError("PNG encoding failed")
        stream = path.open("xb")
        try:
            with stream:
                stream.write(png)
                stream.flush()
                os.fsync(stream.fileno())
            self.commit([r for r in self.rows if r != old] + [row])
        except (Exception, KeyboardInterrupt):
            # An interrupt may arrive just after the atomic CSV replacement.
            # Never remove a file if the new annotation already references it.
            if filename.encode() not in self.csv.read_bytes():
                path.unlink(missing_ok=True)
            raise
        if old:
            (self.root / "images" / old["filename"]).unlink()
        self.update_progress()
        return row

    def revise(self, number, cards, conditions):
        """An identity correction applies to the group. Conditions are per shot."""
        validate_cards(cards, len(self.plan[number - 1]["cards"]))
        rows = []
        for row in self.rows:
            if int(row["arrangement_id"]) == number:
                fields = conditions.get(int(row["capture_number"]), {})
                row = dict(row, ground_truth=json.dumps(cards), **fields)
            rows.append(row)
        self.commit(rows)
        self.update_progress()


# -------------------------- Operator confirmation --------------------------

def prompt_cards(scene, current):
    """An explicit Enter confirms placement. Typing cards corrects the suggestion."""
    print(f"\nArrangement {scene['id']} | {scene['scene']} | {scene['setting']}")
    print("Suggested:", card_text(scene["cards"]))
    print("Place separated face-up cards on the surface, or clear it for an empty scene.")
    while True:
        answer = input(f"Enter confirms placement of [{card_text(current)}], "
                       "or type card IDs separated by spaces (Q cancels): ").strip().upper()
        if answer == "Q":
            return None
        cards = answer.replace(",", " ").split() if answer else current
        try:
            validate_cards(cards, len(scene["cards"]))
            return cards
        except ValueError as error:
            print(error)


def confirm_correction(group, cards):
    if not group or set(json.loads(group[0]["ground_truth"])) == set(cards):
        return True
    print("Only correct a labelling mistake if ALL saved shots show these same cards.")
    return input(f"Type YES to relabel {len(group)} saved shots as {card_text(cards)}: ").strip().upper() == "YES"


def quality(frame, previous):
    """Warnings only. These derived images are never used as dataset inputs."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (96, 54), interpolation=cv2.INTER_AREA)
    warnings = []
    if cv2.Laplacian(gray, cv2.CV_64F).var() < 60:
        warnings.append("Blur?")
    if any(cv2.absdiff(small, other).mean() < 3 for other in previous):
        warnings.append("Similar?")
    return small, " ".join(warnings)


class Arrangement:
    """Own the live controls for one physical setup. The timer starts disarmed."""

    def __init__(self, dataset, number, interval):
        self.dataset = dataset
        self.number = number
        self.scene = dataset.plan[number - 1]
        self.interval = interval
        self.deadline = None
        self.retake = False
        self.review = None
        self.placed = False
        self.frame_time = None
        self.group = dataset.group(number)
        self.cards = json.loads(self.group[0]["ground_truth"]) if self.group else self.scene["cards"]
        self.proposals = {i: suggested_conditions(self.scene, i) for i in range(1, SHOTS + 1)}
        self.previews = {}
        for row in self.group:
            image = cv2.imdecode(np.fromfile(dataset.root / "images" / row["filename"],
                                             dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Unreadable image: {row['filename']}")
            self.remember(row, image)

    def remember(self, row, frame):
        number = int(row["capture_number"])
        others = [p[1] for i, p in self.previews.items() if i != number]
        small, warning = quality(frame, others)
        self.previews[number] = (fit(frame, 220, 119), small, warning)
        if warning:
            print(f"Shot {number}: {warning}  Check the preview. R arms a retake.")

    def next_shot(self):
        if self.retake:
            return int(self.group[-1]["capture_number"])
        return next((i for i in self.proposals if i not in self.previews), None)

    def update(self, cards, conditions):
        self.cards = cards
        if self.group:
            self.dataset.revise(self.number, cards, conditions)
            self.group = self.dataset.group(self.number)

    def edit(self):
        """Pause while the operator types. Edits to future shots stay proposals."""
        cards = prompt_cards(self.scene, self.cards)
        if cards is None or not confirm_correction(self.group, cards):
            return
        records = {int(r["capture_number"]): r for r in self.group}
        print("Edit saved conditions or change a future prompt. Future shots still need review.")
        for i, proposal in self.proposals.items():
            row = records.get(i)
            data = row if row and not pending(row) else proposal
            print(i, "saved" if row else "future", " / ".join(data[f] for f in FIELDS))
        answer = input("Shot to edit (1-5, Enter skips): ").strip()
        changes = {}
        if answer in ("1", "2", "3", "4", "5"):
            i = int(answer)
            row = records.get(i)
            defaults = row if row and not pending(row) else self.proposals[i]
            fields = {}
            for field in FIELDS:
                fields[field] = input(f"{field} [{defaults[field]}]: ").strip() or defaults[field]
            if row:
                changes[i] = fields
            else:
                self.proposals[i] = fields
        self.update(cards, changes)
        self.placed = True

    def take(self, frame):
        shot = self.next_shot()
        if shot is None or not self.placed:
            return
        row = self.dataset.capture(self.number, shot, self.cards, frame,
                                   self.retake, self.frame_time)
        self.remember(row, frame)
        self.group = self.dataset.group(self.number)
        if self.retake or len(self.group) == SHOTS:
            self.deadline = None
        elif self.deadline is not None:
            self.deadline = time.monotonic() + self.interval
        self.retake = False

    def handle(self, key, frame):
        """Return an action only on an explicit next/quit request."""
        if self.review:
            if key == "y":
                changes = {int(r["capture_number"]): self.proposals[int(r["capture_number"])]
                           for r in self.group if pending(r)}
                self.update(self.cards, changes)
                return self.review
            if key == "q":
                return "quit"  # Leave unverified fields blank for the next session.
            if key == "b":
                self.review = None
            if key == "e":
                self.edit()
            return

        if key == "q" or (key == "n" and len(self.group) == SHOTS and not self.retake):
            self.deadline = None
            action = "quit" if key == "q" else "next"
            if any(pending(r) for r in self.group):
                self.review = action
                return
            return action
        if key == "e":
            self.deadline = None
            self.edit()
            return
        if not self.placed:
            if key in ("\r", "\n"):
                self.placed = True
            return
        if key == "r" and self.group:
            self.deadline = None
            self.retake = not self.retake
        elif key == " " and self.next_shot():
            self.deadline = None if self.deadline is not None else time.monotonic() + self.interval
        elif key == "c":
            self.deadline = None
            self.take(frame)
        elif self.deadline is not None and time.monotonic() >= self.deadline:
            self.take(frame)


# -------------------------- OpenCV interface --------------------------

def fit(frame, width, height):
    """Letterbox a display copy, even when a camera negotiates a 4:3 resolution."""
    h, w = frame.shape[:2]
    scale = min(width / w, height / h)
    w, h = round(w * scale), round(h * scale)
    x, y = (width - w) // 2, (height - h) // 2
    panel = np.zeros((height, width, 3), np.uint8)
    panel[y:y+h, x:x+w] = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    return panel


def draw_ui(state, frame):
    ds = state.dataset
    counts = progress(ds.split, ds.rows)
    panel = np.full((736, 1200, 3), (29, 26, 23), np.uint8)

    def text(value, x, y, size=0.6, color=WHITE, width=1150):
        w = cv2.getTextSize(value, FONT, size, 1)[0][0]
        size *= min(1, width / max(w, 1))
        cv2.putText(panel, value, (x, y), FONT, size, color, 1, cv2.LINE_AA)

    text(ds.split.upper() + "   /   CARD COLLECTION", 20, 32, 0.72, GREEN)
    text(f"Arrangement  {state.number:02d} / {len(ds.plan)}", 440, 32)
    text(f"{len(ds.rows)} / {TARGETS[ds.split]} images", 749, 32)
    text(f"{counts['unique_classes']} / 52 classes", 1000, 32)
    panel[46:50] = (64, 60, 55)
    panel[46:50, :round(1200 * len(ds.rows) / TARGETS[ds.split])] = GREEN

    shot = state.next_shot()
    if state.review:
        text("Check the actual conditions for every shot", 22, 93, 0.83)
        text("SHOT     CONDITION / LIGHTING / BACKGROUND / CAMERA ANGLE", 22, 132, 0.57, MUTED)
        for i, row in enumerate(state.group):
            num = int(row["capture_number"])
            data = state.proposals[num] if pending(row) else row
            text(str(num), 28, 180 + i * 60, 0.73, GREEN)
            text(" / ".join(data[f] for f in FIELDS), 103, 180 + i * 60, 0.6, WHITE, 680)
        text("Y confirms all displayed values. Q defers unverified shots.", 22, 482, 0.62, AMBER)
    else:
        panel[62:512, 12:812] = fit(frame, 800, 450)

    text(f"{state.scene['scene'].upper()}   /   {len(state.group)} of 5 captured", 840, 93, 0.62, MUTED)
    text("SUGGESTED CARDS", 840, 141, 0.49, MUTED)
    text(card_text(state.scene["cards"]), 840, 176, 0.84)
    confirmed = state.placed or state.review
    text("CONFIRMED CARDS" if confirmed else "AWAITING PLACEMENT", 840, 219, 0.49, MUTED)
    text(card_text(state.cards), 840, 253, 0.84, GREEN if confirmed else AMBER)
    text("SCENE", 840, 301, 0.49, MUTED)
    text(state.scene["setting"], 840, 333, 0.77, WHITE, 335)
    if state.review:
        status = "Verify conditions"
    elif not state.placed:
        status = "Place cards + Enter"
    elif not shot:
        status = "Ready for review"
    elif state.deadline is None:
        status = "Retake armed" if state.retake else "Paused"
    else:
        status = f"Capture in {max(0, state.deadline - time.monotonic()):.1f} s"
    if shot and not state.review:
        hint = state.proposals[shot]["condition"]
        text(f"Shot {shot}   /   {hint}", 840, 399, 0.63, WHITE, 333)
    text(status, 840, 472, 0.92, AMBER if state.retake else GREEN, 338)

    for i in range(1, SHOTS + 1):
        x = 12 + (i - 1) * 239
        warning = ""
        panel[549:668, x:x + 220] = (42, 37, 34)
        if i in state.previews:
            thumb, _, warning = state.previews[i]
            panel[549:668, x:x + 220] = thumb
        title = warning or ("Saved" if i in state.previews else state.scene["variations"][i - 1])
        text(f"{i}   {title}", x + 1, 540, 0.52, AMBER if warning else GREEN if i == shot else MUTED, 214)
    if state.review:
        action = "continue" if state.review == "next" else "exit"
        controls = f"Y  Confirm and {action}      E  Edit in terminal      B  Back      Q  Save unfinished and exit"
    elif not state.placed:
        controls = "ENTER  Confirm cards on table      E  Correct in terminal      Q  Exit"
    else:
        controls = "SPACE  Start / pause     C  Capture     N  Review & next     R  Toggle retake     E  Edit in terminal     Q  Quit"
    text(controls, 19, 711, 0.62)
    return panel


def collect(ds, interval, camera):
    number = progress(ds.split, ds.rows)["next_arrangement"]
    if number is None:
        print("This split is complete.")
        return

    state = Arrangement(ds, number, interval)
    if len(state.group) == SHOTS:
        # A previous session ended before its condition review. No relabelling
        # or new captures are required to confirm these saved shots.
        state.review = "next"
    else:
        cards = prompt_cards(state.scene, state.cards)
        if cards is None or not confirm_correction(state.group, cards):
            return
        state.update(cards, {})
        state.placed = True

    cap = open_camera(camera)
    if cap is None:
        print("Could not open the camera. No new images captured.")
        return
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1140, 699)
        print("Use the OpenCV window for capture. E pauses for terminal input.")
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Camera read failed. Reopen the collector to resume.")
                break
            state.frame_time = datetime.now().astimezone()
            cv2.imshow(WINDOW, draw_ui(state, frame))
            keycode = cv2.waitKey(15)
            key = chr(keycode & 0xff).lower() if keycode >= 0 else ""
            action = state.handle(key, frame)
            if action == "quit":
                break
            if action == "next":
                number = progress(ds.split, ds.rows)["next_arrangement"]
                if number is None:
                    print("Collection complete.")
                    break
                state = Arrangement(ds, number, interval)
                # New arrangements always require placement confirmation and
                # a fresh Space or C. No previous countdown can carry over.
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=TARGETS, help="skip the split prompt")
    parser.add_argument("--status", action="store_true",
                        help="audit one split or both without a camera or writes")
    parser.add_argument("--interval", type=float, default=3.0, help="seconds between shots")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    args = parser.parse_args()
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be a positive, finite number")

    if args.status:
        for split in ([args.split] if args.split else TARGETS):
            ds = Dataset(split, inspect=True)
            summary(split, ds.rows, ds.issues)
        return

    split = args.split
    while split not in TARGETS:
        split = input("Collect pilot (25 images) or test (200 images)? ").strip().lower()
        if split == "q":
            return
    ds = Dataset(split)
    if ds.issues:
        summary(split, ds.rows, ds.issues)
        print("Resolve the reported file or CSV problems before resuming.")
        return
    try:
        collect(ds, args.interval, args.camera)
    finally:
        rows, issues = load_rows(ds.root, split, ds.plan)
        summary(split, rows, issues)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Reopen the same split to resume.")
    except (OSError, ValueError, RuntimeError, csv.Error, cv2.error) as error:
        raise SystemExit(f"Collection stopped: {redact(error)}")
