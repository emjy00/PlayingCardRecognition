"""Desktop UI for managed datasets and isolated local training jobs."""
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
from PySide6.QtCore import QProcess, QTemporaryDir, Qt
from PySide6.QtWidgets import (QComboBox, QFileDialog, QHBoxLayout, QLabel, QPushButton,
                               QSpinBox, QTextBrowser, QVBoxLayout, QWidget)

from dataset_library import DECK, LIBRARY, image_at
from manager_jobs import read
from privacy import redact


class Manager(QWidget):
    def __init__(self, window, preview):
        super().__init__()
        self.win = window
        self.process = self.data = self.report = None
        self.index = 0
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 16, 0, 0)
        layout.setSpacing(12)

        def row(parent, *widgets):
            line = QHBoxLayout()
            for widget in widgets:
                if widget is None:
                    line.addStretch()
                elif isinstance(widget, str):
                    line.addWidget(QLabel(widget))
                else:
                    line.addWidget(widget)
            parent.addLayout(line)

        def action(name, handler, primary=False):
            btn = QPushButton(name)
            btn.clicked.connect(handler)
            if primary:
                btn.setObjectName("primary")
            return btn

        self.datasets = QComboBox()
        self.datasets.setMinimumWidth(215)
        self.policy = QComboBox()
        self.policy.addItems(["Keep existing splits", "New automatic split"])
        self.share = QSpinBox()
        self.share.setRange(50, 90)
        self.share.setValue(80)
        self.share.setSuffix("%")
        self.share.setToolTip("Training share for new splits. The rest goes to validation and test.")
        self.add = action("Import folder", self.choose, True)
        row(layout, "Dataset", self.datasets, None, self.policy, "Train", self.share, self.add)
        self.summary = QLabel()
        self.summary.setObjectName("muted")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        columns = QHBoxLayout()
        layout.addLayout(columns, 1)
        left = QVBoxLayout()
        columns.addLayout(left, 3)
        self.preview = preview("")
        left.addWidget(self.preview, 1)
        self.prev = action("Previous", lambda: self.move(-1))
        self.next = action("Next", lambda: self.move(1))
        self.position = QLabel()
        self.overlay = QComboBox()
        self.overlay.addItems(["Annotations", "Predictions", "Original"])
        row(left, self.prev, None, self.position, None, self.overlay, self.next)
        right = QVBoxLayout()
        columns.addLayout(right, 2)
        self.details = QTextBrowser()
        self.details.setMinimumHeight(95)
        right.addWidget(self.details, 1)
        self.models = QComboBox()
        self.models.setMinimumWidth(220)
        self.use = action("Use for recognition", self.activate)
        row(right, self.models, None, self.use)
        self.start = QComboBox()
        self.start.addItems(["Fine-tune selected", "Train from scratch"])
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 1000)
        self.epochs.setValue(10)
        self.train = action("Train", lambda: self.launch("train"), True)
        row(right, self.start, None, "Epochs", self.epochs, self.train)
        self.split = QComboBox()
        self.split.addItems(["test", "val", "train", "all"])
        self.size = QComboBox()
        self.size.addItems(["640", "416", "320", "128"])
        self.evaluate = action("Evaluate", lambda: self.launch("evaluate"))
        row(right, "Split", self.split, None, "Size", self.size, self.evaluate)
        self.hint = QLabel()
        self.hint.setObjectName("muted")
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)
        self.progress = QLabel("")
        self.progress.setTextFormat(Qt.PlainText)
        self.progress.setWordWrap(True)
        self.stop = action("Cancel job", self.cancel)
        self.stop.hide()
        row(layout, self.progress, self.stop)
        self.inputs = [self.datasets, self.policy, self.share, self.add, self.models, self.use,
                       self.epochs, self.start, self.train, self.split, self.size, self.evaluate]
        self.datasets.currentIndexChanged.connect(self.select)
        self.models.currentIndexChanged.connect(self.update_controls)
        self.start.currentIndexChanged.connect(self.update_controls)
        self.overlay.currentIndexChanged.connect(self.draw)
        self.refresh()

    def refresh(self, dataset=None, model=None):
        for combo, directory, filename, selected in [
                (self.datasets, "datasets", "dataset.json", dataset),
                (self.models, "models", "model.json", model)]:
            old = selected or combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            if combo is self.models:
                combo.addItem("Original · 52 cards", "")
            for p in sorted((LIBRARY / directory).glob("*/" + filename), reverse=True):
                combo.addItem(redact(p.parent.name), p.parent.name)
            if combo.count():
                combo.setCurrentIndex(max(0, combo.findData(old)))
            combo.blockSignals(False)
        self.select()

    def select(self):
        self.data = self.report = None
        self.index = 0
        self.overlay.setCurrentIndex(0)
        if self.datasets.currentData():
            self.folder = LIBRARY / "datasets" / self.datasets.currentData()
            try:
                self.data = read(self.folder / "dataset.json")
                if (self.folder / "evaluation.json").is_file():
                    self.report = read(self.folder / "evaluation.json")
                splits = Counter(r["split"] for r in self.data["items"])
                self.split.setCurrentText(next(s for s in ("test", "val", "train") if splits[s]))
            except (OSError, ValueError, KeyError, StopIteration):
                self.data = None
                self.progress.setText("Cannot read this dataset. Import it again.")
        self.update_controls()
        self.draw()

    def update_controls(self):
        if self.process:
            return
        model = self.models.currentData()
        details = []
        ready = False
        if model:
            try:
                meta = read(LIBRARY / "models" / model / "model.json")
                compatible = set(meta["names"]) == set(DECK)
                details.append(f"Validation • {meta['epochs']} epoch(s) at {meta['size']} px\n"
                               f"Trained on {meta['dataset']}")
                details.extend(f"{k.split('/')[-1]}  {v:.3f}" for k,v in meta["metrics"].items())
            except (OSError, ValueError, KeyError):
                compatible = False
                details.append("Model information unavailable.")
        else:
            compatible = True
        self.use.setEnabled(compatible)
        self.use.setToolTip("Recognition requires all 52 card classes.")
        if self.data:
            items = self.data["items"]
            counts = Counter(r["split"] for r in items)
            boxes = Counter(r["split"] for r in items if r["boxes"] is not None)
            ready = bool(boxes["val"] and any(r["boxes"] and r["split"] == "train" for r in items))
            fmt = " · ".join(f"{k} {v}" for k,v in self.data["formats"].items())
            self.summary.setText(f"{len(items)} images   •   Train {counts['train']}    Validation "
                                 f"{counts['val']}    Test {counts['test']}   •   {fmt}")
            details.extend(f"Skipped {v} {k}" for k,v in self.data["skipped"].items())
            if self.report:
                r = self.report
                c = r["counts"]
                details.append(f"\nLast evaluation • {r['model']} • {r['split']} • {r['size']} px")
                details.append(f"{len(r['records'])} images • {c.get('labeled',0)} scored")
                if c.get("labeled"):
                    details.append(f"Precision {r['precision']:.1%}   Recall {r['recall']:.1%}   F1 {r['f1']:.1%}")
                    details.append(f"Exact matches {c['exact']} / {c['labeled']}")
            details.append(f"\n{len(self.data['counts'])} classes • label counts")
            details.append("    ".join(f"{k} × {v}" for k,v in sorted(self.data["counts"].items())))
            self.hint.setText("Training uses boxed images and explicit empty label files only. "
                              "Evaluate on test for held-out results. Size applies to both jobs." if ready else
                              "Training needs boxes in train and labels in validation. "
                              "Unlabeled images receive predictions only. Use a new automatic split if needed.")
        else:
            self.summary.setText("Import a folder to create a private local copy. Original files stay unchanged.")
            self.hint.setText("Keep existing splits honors train, val, valid and test folders. "
                              "For new splits, the remainder is divided between validation and test.")
        self.details.setPlainText(redact("\n".join(details)) or "Class counts and evaluation results will appear here.")
        self.train.setEnabled(ready)
        self.evaluate.setEnabled(bool(self.data))
        self.overlay.setEnabled(bool(self.data))
        self.overlay.model().item(1).setEnabled(bool(self.report))
        self.prev.setEnabled(bool(self.data))
        self.next.setEnabled(bool(self.data))

    def move(self, delta):
        self.index = (self.index + delta) % len(self.data["items"])
        self.draw()

    def draw(self):
        if not self.data:
            self.position.clear()
            self.preview.reset("Import a folder of photos, YOLO labels or CSV annotations.")
            return
        items = self.data["items"]
        row = items[self.index]
        self.position.setText(f"{self.index+1} / {len(items)}  ·  {row['split']}")
        try:
            image = image_at(self.folder / row["file"])
            if image is None:
                raise ValueError
        except (OSError, ValueError, cv2.error):
            self.preview.reset("Unable to read this image.")
            return
        boxes = row["boxes"] or []
        caption = ", ".join(row["labels"] or []) or ("Unlabeled" if row["labels"] is None else "Empty")
        if self.overlay.currentIndex() == 1 and self.report:
            record = next((r for r in self.report["records"] if r["file"] == row["file"]), None)
            boxes = record["predictions"] if record else []
            caption = "No detections" if record else "Outside the evaluated split"
        if self.overlay.currentIndex() != 2:
            h,w = image.shape[:2]
            scale = max(.5, max(h,w)/1150)
            for name,x,y,bw,bh,*score in boxes:
                a,b = int((x-bw/2)*w), int((y-bh/2)*h)
                cv2.rectangle(image, (a,b), (int((x+bw/2)*w),int((y+bh/2)*h)), (90,240,160), max(2,int(scale*3)))
                text = name + (f" {score[0]:.0%}" if score else "")
                cv2.putText(image, text, (a,max(int(22*scale),b-3)), 0, scale, (50,235,240), 2)
            if not boxes:
                cv2.putText(image, caption, (6,int(28*scale)), 0, scale, (50,235,240), 2)
        self.preview.show_frame(image)

    def activate(self):
        selected = self.models.currentData()
        self.win.recognition_model = LIBRARY / "models" / selected if selected else None
        self.win.model = None
        self.win.model_badge.setText("●   CPU · " + (selected or "Original"))
        self.progress.setText("Selected for Recognition. Guided research comparisons keep the original model.")

    def choose(self):
        source = QFileDialog.getExistingDirectory(self, "Select dataset folder")
        if source:
            self.launch("import", source)

    def launch(self, job, source=""):
        if self.process:
            return
        try:
            LIBRARY.mkdir(exist_ok=True)
        except OSError as exc:
            self.progress.setText(redact(exc))
            return
        self.tmp = QTemporaryDir()
        self.staging = QTemporaryDir(str(LIBRARY / ".job-XXXXXX"))
        if not self.tmp.isValid() or not self.staging.isValid():
            self.progress.setText("Cannot create temporary workspace.")
            return
        self.job, self.result, self.error = job, None, None
        self.process = proc = QProcess(self)
        proc.setWorkingDirectory(self.tmp.path())
        proc.readyReadStandardOutput.connect(self.receive)
        proc.setStandardErrorFile(QProcess.nullDevice())
        proc.finished.connect(self.finish)
        proc.errorOccurred.connect(self.failed)
        payload = dict(job=job, source=source, staging=self.staging.path(), preserve=self.policy.currentIndex()==0,
                       percent=self.share.value(), dataset=self.datasets.currentData(),
                       model=self.models.currentData(), scratch=self.start.currentIndex()==1,
                       epochs=self.epochs.value(), size=int(self.size.currentText()), split=self.split.currentText())
        for widget in self.inputs:
            widget.setEnabled(False)
        self.win.busy(True)
        self.stop.show()
        self.progress.setText("Starting local job…")
        proc.start(sys.executable, ["-B", "-u", str(Path(__file__).with_name("manager_jobs.py"))])
        proc.write((json.dumps(payload)+"\n").encode())
        proc.closeWriteChannel()

    def receive(self):
        while self.process.canReadLine():
            line = bytes(self.process.readLine())
            if not line.startswith(b"CARDLAB "):
                continue
            data = json.loads(line[8:])
            if "status" in data:
                self.progress.setText(redact(data["status"]))
            if "done" in data:
                self.result = data["done"]
            if "error" in data:
                self.error = redact(data["error"])

    def cancel(self):
        if self.process:
            self.error = "Job canceled."
            self.process.kill()

    def failed(self, reason):
        if reason == QProcess.FailedToStart:
            self.error = "Could not start the local Python worker."
            self.finish(-1)

    def finish(self, code):
        self.receive()
        self.process.deleteLater()
        self.process = None
        self.tmp.remove()
        self.staging.remove()
        self.stop.hide()
        self.win.busy(False)
        for widget in self.inputs:
            widget.setEnabled(True)
        if code or not self.result:
            self.update_controls()
            self.progress.setText(self.error or "Job stopped unexpectedly. Check available memory and disk space.")
            return
        self.refresh(self.result if self.job == "import" else None, self.result if self.job == "train" else None)
        if self.job == "evaluate" and self.report:
            first = self.report["records"][0]["file"]
            self.index = next(i for i,r in enumerate(self.data["items"]) if r["file"] == first)
            self.overlay.setCurrentIndex(1)
        self.progress.setText({"train":"Model saved. Select Use for recognition to switch card models.",
                               "import":"Dataset imported.", "evaluate":"Evaluation saved."}[self.job])
