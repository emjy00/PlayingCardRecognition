"""CardLab desktop workspace."""
from privacy import redact
import csv
import json
import os
import sys
from workspace import ASSETS, FROZEN
from datetime import datetime
from pathlib import Path

import torch  # Load the CPU runtime before Qt loads its Windows DLLs.
import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, QSettings
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QVBoxLayout, QHBoxLayout, QComboBox, QPushButton,
    QSpinBox, QTabWidget, QFileDialog, QDialog, QFormLayout, QDialogButtonBox,
    QLineEdit, QMessageBox, QProgressBar, QSizePolicy, QTextBrowser, QFrame
)
from collect_dataset import Dataset, TARGETS, progress, suggested_conditions, pending, validate_cards
from engine import ROOT, MODEL, prepare_previews
from tasks import Task
from exchange import Exchange

RESULTS = ROOT / "results"


def label(text, kind=""):
    widget = QLabel(text)
    widget.setObjectName(kind)
    return widget


def button(text, callback, primary=False):
    widget = QPushButton(text)
    widget.setCursor(Qt.PointingHandCursor)
    widget.clicked.connect(callback)
    if primary:
        widget.setObjectName("primary")
    return widget


def combo(items):
    widget = QComboBox()
    widget.addItems(items)
    return widget


def line(layout, *items):
    row = QHBoxLayout()
    for item in items:
        if item is None:
            row.addStretch()
        else:
            row.addWidget(item)
    layout.addLayout(row)
    return row


def panel():
    box = QFrame()
    box.setObjectName("panel")
    layout = QVBoxLayout(box)
    layout.setContentsMargins(18, 16, 18, 16)
    layout.setSpacing(12)
    return box, layout


class Preview(QLabel):
    def __init__(self, message):
        super().__init__(message)
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setMinimumSize(100, 90)
        self.setObjectName("preview")
        self.original = None

    def show_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.original = QPixmap.fromImage(QImage(rgb.data, rgb.shape[1], rgb.shape[0],
                                                 rgb.strides[0], QImage.Format_RGB888))
        self.fit()

    def fit(self):
        if self.original:
            self.setPixmap(self.original.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit()

    def reset(self, text):
        self.original = None
        self.setText(text)


class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CardLab   /   Playing card recognition")
        self.resize(1250, 805)
        self.task = self.model = self.last = self.report_path = None
        self.recognition_model = self.manager = None
        self.config = QSettings("CardLab", "Desktop")
        self.options = {k: self.config.value(k, v, type=type(v)) for k, v in dict(
            camera=0, resolution="1280 × 720", confidence=50, low=50, high=150,
            crop=250, border=20, min_area=3000, max_percent=85, epsilon=20, close=0).items()}
        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 18, 24, 15)
        outer.setSpacing(15)
        self.settings_btn = button("Settings", self.configure)
        self.model_badge = label("●   Local CPU", "accent")
        line(outer, label("♠  CardLab", "brand"), label("   /   VISION WORKSPACE", "muted"), None,
             self.model_badge,
             self.settings_btn)
        self.tabs = QTabWidget()
        outer.addWidget(self.tabs, 1)
        self.live, self.data, self.study = [self.page(name) for name in
                                             ("Recognition", "Dataset", "Evaluation")]
        self.live_page()
        self.data_page()
        self.study_page()
        self.status = label("Ready   ·   Camera off", "muted")
        self.status.setWordWrap(True)
        outer.addWidget(self.status)
        self.exchange = Exchange(self)
        self.tabs.addTab(self.exchange, "Research & reports")
        if not FROZEN:
            from dataset_manager import Manager
            self.manager = Manager(self, Preview)
            self.tabs.addTab(self.manager, "Dataset Manager")
        self.tabs.currentChanged.connect(lambda _: self.exchange.refresh())
        if FROZEN:
            self.tabs.setCurrentWidget(self.exchange)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(33)

    def page(self, name):
        page = QWidget()
        self.tabs.addTab(page, name)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 16, 0, 0)
        layout.setSpacing(14)
        return layout

    def live_page(self):
        self.mode = combo(["Hybrid", "Baseline", "Compare", "Geometry", "Crops only", "Legacy"])
        self.size_input = combo(["640", "320"])
        self.view = combo(["Detections", "Original", "Edges", "Rectified cards"])
        self.mode.currentTextChanged.connect(self.mode_changed)
        self.view.currentTextChanged.connect(self.redraw)
        self.open_btn = button("Open image", self.open_image)
        self.start_btn = button("Start camera", lambda: self.toggle("live"), True)
        self.save_btn = button("Save snapshot", self.snapshot)
        self.save_btn.setEnabled(False)
        line(self.live, label("Pipeline"), self.mode, label("Input"), self.size_input,
             None, self.open_btn, self.start_btn)
        middle = QHBoxLayout()
        self.live.addLayout(middle, 1)
        box, body = panel()
        middle.addWidget(box, 4)
        self.source = label("CAMERA  /  STANDBY", "muted")
        line(body, self.source, None, self.view)
        self.left = Preview("♠    ♥    ♦    ♣\n\nStart the camera or open a photo\nwith up to three face-up cards.")
        self.right = Preview("Hybrid")
        self.right.hide()
        line(body, self.left, self.right)
        line(body, label("Separate cards and keep all corners visible.", "muted"), None, self.save_btn)
        aside, side = panel()
        aside.setMinimumWidth(260)
        middle.addWidget(aside, 1)
        side.addWidget(label("Detected cards", "title"))
        self.cards = QTextBrowser()
        self.cards.setMinimumWidth(220)
        self.cards.setText("Waiting for input")
        side.addWidget(self.cards, 1)
        side.addWidget(label("PERFORMANCE", "muted"))
        self.speed = label("—  FPS", "brand")
        self.timing = label("No measurements yet")
        side.addWidget(self.speed)
        side.addWidget(self.timing)
        side.addWidget(label("Frame time  /  YOLO time", "muted"))

    def mode_changed(self):
        self.view.setCurrentIndex(0)
        mode = self.mode.currentText()
        for i in [2, 3]:
            self.view.model().item(i).setEnabled(mode != "Baseline")
        self.size_input.setEnabled(mode != "Geometry")

    def data_page(self):
        self.split = combo(["pilot", "test"])
        self.collect_btn = button("Start camera", lambda: self.toggle("collect"), True)
        self.photo_btn = button("Add photo", self.add_photo)
        self.capture_btn = button("Capture & review", self.capture, True)
        self.capture_btn.setEnabled(False)
        self.review_btn = button("Review pending", self.review)
        self.count = label("", "accent")
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        line(self.data, label("Collection plan", "title"), self.split, None, self.count, self.collect_btn)
        self.data.addWidget(self.bar)
        row = QHBoxLayout()
        self.data.addLayout(row, 1)
        self.camera = Preview("Add a photo from this PC or start the camera.")
        row.addWidget(self.camera, 3)
        box, body = panel()
        box.setMinimumWidth(285)
        row.addWidget(box, 1)
        body.addWidget(label("SHOT GUIDE", "muted"))
        self.guide = label("", "title")
        self.guide.setWordWrap(True)
        body.addWidget(self.guide)
        body.addStretch()
        hint = label("Confirm the identities and conditions for each shot. Use a separate session for the test split.", "muted")
        hint.setWordWrap(True)
        body.addWidget(hint)
        body.addWidget(self.review_btn)
        body.addWidget(self.photo_btn)
        body.addWidget(self.capture_btn)
        self.split.currentTextChanged.connect(self.plan)
        self.plan()

    def plan(self):
        split = self.split.currentText()
        self.number = None
        self.photo_btn.setEnabled(False)
        self.capture_btn.setEnabled(False)
        self.review_btn.hide()
        try:
            self.ds = Dataset(split)
            if self.ds.issues:
                raise ValueError(self.ds.issues[0])
            state = progress(split, self.ds.rows)
            n = state["next_arrangement"]
            self.bar.setRange(0, TARGETS[split])
            self.bar.setValue(len(self.ds.rows))
            self.count.setText(f"{len(self.ds.rows)} / {TARGETS[split]} frames   ·   {state['unique_classes']} / 52 cards")
            if not n:
                self.guide.setText("Collection complete")
                return
            self.number = n
            scene = self.ds.plan[n-1]
            group = self.ds.group(n)
            self.labels = json.loads(group[0]["ground_truth"]) if group else scene["cards"]
            self.unreviewed = next((r for r in group if pending(r)), None)
            self.shot = int(self.unreviewed["capture_number"]) if self.unreviewed else next(
                i for i in range(1, 6) if str(i) not in [r["capture_number"] for r in group])
            self.fields = suggested_conditions(scene, self.shot)
            self.guide.setText(f"Arrangement {n}   ·   {self.shot}/5\n\n" +
                ("   ".join(self.labels) or "Empty table") + "\n\n" + scene["setting"].capitalize()
                + "\n" + scene["variations"][self.shot-1].capitalize())
            self.review_btn.setVisible(bool(self.unreviewed))
            self.photo_btn.setEnabled(not self.task and not self.unreviewed)
        except Exception as exc:
            self.number = None
            self.guide.setText(redact(exc))

    def add_photo(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose a dataset photo", "", "Images (*.png *.jpg *.jpeg *.bmp *.webp)")
        if not path:
            return
        try:
            image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        except (OSError, ValueError, cv2.error):
            image = None
        if image is None:
            QMessageBox.warning(self, "Add photo", "Unable to read this photo. Choose another image.")
            return
        self.confirm(image, False, imported=True)

    def review(self):
        image = cv2.imread(str(self.ds.root / "images" / self.unreviewed["filename"]))
        self.confirm(image, True)

    def capture(self):
        self.confirm(self.last[0], False)

    def confirm(self, image, saved, imported=False):
        if image is None:
            QMessageBox.warning(self, "Review", "Unable to read frame.")
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Review original frame")
        form = QFormLayout(dialog)
        preview = Preview("")
        preview.setMinimumSize(480, 235)
        preview.show_frame(image)
        form.addRow(preview)
        cards = QLineEdit(" ".join(self.labels))
        form.addRow("Cards in arrangement", cards)
        form.addRow(label("Identity corrections apply to every shot in this arrangement.", "muted"))
        fields = {k: QLineEdit(v) for k, v in self.fields.items()}
        for k, edit in fields.items():
            form.addRow(k.replace("_", " ").title(), edit)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec():
            try:
                actual = cards.text().upper().replace(",", " ").split()
                validate_cards(actual, len(self.labels))
                values = {k: e.text().strip() for k, e in fields.items()}
                if not all(values.values()):
                    raise ValueError("Complete all condition fields.")
                if imported:
                    values["condition"] = "photo / " + values["condition"]
                if not saved:
                    self.ds.capture(self.number, self.shot, self.labels if self.ds.group(self.number)
                                    else actual, image)
                self.ds.revise(self.number, actual, {self.shot: values})
            except Exception as exc:
                QMessageBox.warning(self, "Review", redact(exc))
            self.plan()

    def study_page(self):
        self.target = combo(["pilot", "test"] if FROZEN else ["public", "pilot", "test"])
        self.run_btn = button("Run comparison", lambda: self.toggle("study"), True)
        line(self.study, label("Benchmark", "title"), self.target, None,
             button("Results folder", self.folder), self.run_btn)
        description = label("", "muted")
        def describe(split):
            description.setText("Public  ·  200 synthetic images  ·  Training overlap unknown" if split == "public"
                                else f"{split.title()}  ·  {TARGETS[split]} human-reviewed images")
        self.target.currentTextChanged.connect(describe)
        describe(self.target.currentText())
        self.study.addWidget(description)
        self.history = combo([])
        self.history.currentTextChanged.connect(self.show_report)
        self.study.addWidget(self.history)
        self.table = QTextBrowser()
        self.table.setMaximumHeight(175)
        self.study.addWidget(self.table)
        self.plot = Preview("Capture and review a complete split to generate comparison charts.")
        self.study.addWidget(self.plot, 1)
        self.reload_reports()

    def reload_reports(self):
        self.history.clear()
        self.history.addItems(sorted([p.parent.name for p in RESULTS.glob("*/summary.csv")], reverse=True))
        if not self.history.count():
            self.table.setText("Run comparison to benchmark Baseline and Hybrid at 640 px.")

    def show_report(self, name):
        if not name:
            return
        path = RESULTS / name
        try:
            html = "<table cellspacing='8'><tr>" + "".join(f"<th>{s}</th>" for s in
                   ["Pipeline", "Input", "Precision", "Recall", "F1", "Exact set", "Median"]) + "</tr>"
            with (path / "summary.csv").open(encoding="utf-8") as stream:
                for r in csv.DictReader(stream):
                    html += f"<tr><td>{r['mode']}</td><td>{r['size']}</td>" + "".join(
                        f"<td>{float(r[k]):.1%}</td>" for k in ("precision","recall","f1","exact"))
                    html += f"<td>{float(r['median_ms']):.1f} ms</td></tr>"
            self.table.setHtml(html + "</table>")
            image = cv2.imread(str(path / "comparison.png"))
            if image is not None:
                self.plot.show_frame(image)
            else:
                self.plot.reset("Chart unavailable")
        except Exception as exc:
            self.table.setText(redact(exc))

    def folder(self):
        RESULTS.mkdir(exist_ok=True)
        os.startfile(str(RESULTS / self.history.currentText()))

    def configure(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Camera & processing")
        form = QFormLayout(dialog)
        inputs = {}
        for key, title, lo, hi in [
            ("camera","Camera index",0,15), ("confidence","Minimum score (%)",1,99),
            ("low","Canny low",0,254), ("high","Canny high",1,255),
            ("crop","Crop width (5:7)",100,600), ("border","Crop border",0,100),
            ("min_area","Minimum area (px²)",100,500000),
            ("max_percent","Maximum frame area (%)",1,100),
            ("epsilon","Polygon tolerance (‰)",1,100),
            ("close","Morphological closing (0 off, 1 on)",0,1)]:
            spin = QSpinBox()
            spin.setRange(lo, hi)
            spin.setValue(self.options[key])
            if key == "crop":
                spin.setSingleStep(5)
            form.addRow(title, spin)
            inputs[key] = spin
        res = combo(["640 × 480", "1280 × 720", "1920 × 1080"])
        res.setCurrentText(self.options["resolution"])
        form.addRow("Requested resolution", res)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec():
            values = {k: s.value() for k, s in inputs.items()}
            if values["low"] >= values["high"] or values["crop"] % 5:
                QMessageBox.warning(self, "Settings", "Use low < high and a crop width divisible by five.")
                return
            self.options.update(values, resolution=res.currentText())
            for key, value in self.options.items():
                self.config.setValue(key, value)

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose a photo", "", "Images (*.png *.jpg *.jpeg *.bmp *.webp)")
        if path:
            self.toggle("live", path)

    def toggle(self, job, path=None, partial=False):
        if self.task:
            self.task.requestInterruption()
            self.status.setText("Stopping…")
            return
        if not MODEL.is_file() and (job=="study" or job=="live" and not self.recognition_model
                                     and self.mode.currentText()!="Geometry"):
            self.tabs.setCurrentWidget(self.exchange)
            self.status.setText("Import or download the model to continue.")
            return
        settings = {k: v for k, v in self.options.items() if k not in ("camera", "resolution")}
        settings["confidence"] = self.options["confidence"]/100
        self.task = Task(job, settings, self.options["camera"], self.options["resolution"],
                         self.mode.currentText(), int(self.size_input.currentText()), path,
                         self.target.currentText(), self.model, partial=partial,
                         model_folder=self.recognition_model)
        self.task.status.connect(self.status.setText)
        self.task.error.connect(self.failed)
        self.task.report.connect(self.completed)
        self.task.finished.connect(self.done)
        self.failed_message = ""
        self.last = None
        self.save_btn.setEnabled(False)
        self.busy(True)
        if job == "live":
            self.source.setText("PREPARING INPUT")
            self.left.reset("Preparing preview…")
            self.right.hide()
            self.cards.clear()
            self.speed.setText("—  FPS")
            self.timing.clear()
        self.task.start()

    def busy(self, state):
        self.photo_btn.setEnabled(bool(not state and self.number and not self.unreviewed))
        for index in range(self.tabs.count()):
            self.tabs.setTabEnabled(index, not state or self.tabs.currentIndex() == index)
        for w in (self.settings_btn, self.mode, self.size_input, self.open_btn, self.split, self.target):
            w.setEnabled(not state)
        if self.mode.currentText() == "Geometry":
            self.size_input.setEnabled(False)
        self.start_btn.setText("Stop" if state else "Start camera")
        self.collect_btn.setText("Stop" if state else "Start camera")
        self.run_btn.setText("Cancel" if state else "Run comparison")

    def failed(self, message):
        self.failed_message = message

    def completed(self, path):
        self.reload_reports()
        self.history.setCurrentText(Path(path).name)
        self.exchange.refresh()

    def done(self):
        self.refresh()
        task = self.task
        self.model = task.model
        self.busy(False)
        self.capture_btn.setEnabled(False)
        self.task = None
        if task.job=="study" and task.partial and not self.failed_message and not task.isInterruptionRequested():
            self.tabs.setCurrentWidget(self.exchange)
        if task.job == "collect":
            self.camera.reset("Add a photo from this PC or start the camera.")
            self.last = None
        if task.job == "live" and self.last and not task.path:
            self.source.setText("LAST FRAME   /   CAMERA OFF")
            if task.frames:
                try:
                    RESULTS.mkdir(exist_ok=True)
                    with (RESULTS / "live.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(dict(at=datetime.now().isoformat(), pipeline=task.mode,
                            size=task.size, fps=task.fps, frames=task.frames, settings=self.options,
                            shape=self.last[0].shape))+"\n")
                except OSError as exc:
                    self.failed_message = redact(exc)
        self.status.setText(self.failed_message or ("Stopped" if task.isInterruptionRequested()
                            else "Complete   ·   Camera off"))
        if self.failed_message:
            if task.job == "live" and not self.last:
                self.left.reset("Input unavailable")
            QMessageBox.warning(self, "CardLab", self.failed_message)
        task.deleteLater()

    def refresh(self):
        if not self.task or self.task.latest is None or self.last is self.task.latest:
            return
        self.last = self.task.latest
        frame, results, fps = self.last
        h, w = frame.shape[:2]
        self.status.setText(f"{w} × {h}   ·   " + ("Local image" if self.task.path else "Camera active"))
        if self.task.job == "collect":
            self.camera.show_frame(frame)
            self.capture_btn.setEnabled(bool(self.number and not self.unreviewed))
            return
        self.save_btn.setEnabled(True)
        self.source.setText("  /  ".join(r["mode"].upper() for r in results))
        if len(results) == 2:
            self.source.setText("LEFT    Baseline     /     RIGHT    Hybrid")
        self.snapshot_settings = dict(self.options, size=self.task.size)
        self.redraw()
        self.speed.setText(f"{fps:.1f}  FPS" if fps else "—  FPS")
        self.timing.setText("\n".join(f"{r['mode']}   {r['ms']:.1f} / {r['inference']:.1f} ms" for r in results))
        html = ""
        for r in results:
            html += f"<p style='color:#91a6bd'>{r['mode'].upper()}</p>"
            if r["mode"] == "Geometry":
                html += f"{len(r['crops'])} candidate boundaries"
            elif not r["cards"]:
                html += "No cards recognized"
            for card, score in sorted(r["cards"].items(), key=lambda x:-x[1]):
                suit = dict(C="♣", D="♦", H="♥", S="♠")[card[-1]]
                color = "#ff8590" if card[-1] in "DH" else "#e9f3ff"
                html += f"<p><b style='font-size:21px;color:{color}'>{card[:-1]} {suit}</b> &nbsp; {score:.1%}</p>"
            if r["unknown"]:
                html += f"<p>{r['unknown']} unknown</p>"
        self.cards.setHtml(html)

    def redraw(self):
        if not self.last or not self.last[1]:
            return
        frame, results, _ = self.last
        index = self.view.currentIndex()
        if index in (2, 3):
            prepare_previews(frame, results[-1])
        self.right.setVisible(len(results) == 2 and index == 0)
        if index == 0:
            for view, result in zip([self.left, self.right], results):
                view.show_frame(result["image"])
        elif index == 1:
            self.left.show_frame(frame)
        elif index == 2 and results[-1]["edges"] is not None:
            self.left.show_frame(cv2.cvtColor(results[-1]["edges"], cv2.COLOR_GRAY2BGR))
        elif index == 3 and results[-1]["crops"]:
            self.left.show_frame(np.hstack(results[-1]["crops"][:3]))
        else:
            self.left.reset("No geometry available for this frame")

    def snapshot(self):
        frame, results, fps = self.last
        path = RESULTS / "snapshots" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        try:
            path.mkdir(parents=True)
            images = {"original":frame}
            details = []
            for r in results:
                prepare_previews(frame, r)
                images[r["mode"]] = r["image"]
                if r["edges"] is not None:
                    images["edges"] = r["edges"]
                images.update({f"crop_{i}":crop for i, crop in enumerate(r["crops"], 1)})
                details.append({k:r[k] for k in ("mode","cards","unknown","ms","inference","passes")})
            for name, image in images.items():
                if not cv2.imwrite(str(path / (name+".png")), image):
                    raise OSError("Failed to save " + name)
            (path / "details.json").write_text(json.dumps(dict(settings=self.snapshot_settings,
                                                results=details, fps=fps), indent=2))
            QMessageBox.information(self, "Saved snapshot", str(path.relative_to(ROOT)))
        except Exception as exc:
            QMessageBox.warning(self, "Save failed", redact(exc))

    def closeEvent(self, event):
        if self.manager and self.manager.process:
            self.status.setText("Cancel the Dataset Manager job or let it finish before closing.")
            event.ignore()
            return
        if self.exchange.job:
            self.status.setText("Wait for the current file operation to finish.")
            event.ignore()
            return
        if self.task:
            self.task.requestInterruption()
            self.status.setText("Closing after the current operation…")
            event.ignore()
            QTimer.singleShot(250, self.close)
        else:
            super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet((ASSETS / "src/theme.qss").read_text(encoding="utf-8"))
    window = Window()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

