"""Guided capture for the portable Windows release."""
from privacy import redact
import hashlib
import time
from pathlib import Path
import os
import sys

import torch  # Windows needs the CPU DLLs before Qt.
import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, QStandardPaths
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QWidget, QLabel, QPushButton, QProgressBar,
    QVBoxLayout, QHBoxLayout, QSizePolicy, QMessageBox, QFileDialog)
from collect_dataset import Dataset, pending, TARGETS, SHOTS
from evaluate import evaluate
from research import export_report, tester_id
from exchange import install_model, Job
from engine import MODEL, DIGEST

TOTAL = TARGETS['test']


def describe(card):
    rank, suit = card[:-1], card[-1]
    name = dict(A='Ace', J='Jack', Q='Queen', K='King').get(rank, rank)
    symbol, suit_name = dict(C='♣ Clubs', D='♦ Diamonds', H='♥ Hearts', S='♠ Spades')[suit].split()
    return f'{name} of {suit_name} ({rank}{symbol})'


def find_model():
    for path in (MODEL, Path(sys.executable).with_name('best.pt'),
                 Path(os.environ['LOCALAPPDATA'])/'CardLab/models/best.pt'):
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == DIGEST:
            if path != MODEL:
                install_model(path)
            return True
    return False


def make_zip(path, notify):
    results = evaluate('test', {}, notify=notify, allow_partial=True)
    notify('Packing photos and results…')
    export_report(results, path, include_images=True)


class Camera(QThread):
    frame = Signal(object)
    error = Signal(str)

    def run(self):
        try:
            for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
                if self.isInterruptionRequested():
                    return
                video = cv2.VideoCapture(0, backend)
                try:
                    if video.isOpened():
                        while not self.isInterruptionRequested():
                            ok, frame = video.read()
                            if not ok:
                                break
                            self.frame.emit(frame)
                            self.msleep(32)
                finally:
                    video.release()
            self.error.emit('Camera unavailable. Check permissions or use Add Photo.')
        except Exception as exc:
            self.error.emit(redact(exc))


class Tester(QWidget):
    status = Signal(str)

    def __init__(self):
        super().__init__()
        self.ds = Dataset('test')
        if self.ds.issues:
            raise ValueError('\n'.join(self.ds.issues[:3]))
        self.camera = self.worker = self.candidate = self.deadline = None
        self.live = False
        self.setWindowTitle('CardLab – Card Testing')
        self.resize(650, min(760, QApplication.primaryScreen().availableGeometry().height()-50))
        self.setMinimumSize(500, 530)
        self.setStyleSheet("""
            QWidget {background:#101824;color:#f3f6fb;font:15px 'Segoe UI'}
            QLabel#title {font-size:24px;font-weight:700}
            QLabel#prompt {font-size:19px;font-weight:600}
            QLabel#muted {color:#aabdd1;font-size:14px}
            QLabel#accent {color:#66e3c1;font-weight:600}
            QLabel#preview {background:#08101b;border:1px solid #344557;border-radius:14px;
                color:#aabdd1;font-size:17px}
            QProgressBar {background:#29394a;border:0;border-radius:4px}
            QProgressBar::chunk {background:#66e3c1;border-radius:4px}
            QPushButton {background:#243447;border:1px solid #394e64;border-radius:9px;
                min-height:42px;font-weight:600}
            QPushButton:hover {background:#344960}
            QPushButton#primary:enabled {background:#66e3c1;color:#071e20;border:0}
            QPushButton#primary:hover:enabled {background:#97f6d7}
            QPushButton:disabled {color:#74869a;background:#1a2636;border-color:#263549}
        """)
        box = QVBoxLayout(self)
        box.setContentsMargins(26,22,26,22)
        box.setSpacing(10)

        def label(text, style, layout=box):
            item = QLabel(text)
            item.setObjectName(style)
            item.setTextFormat(Qt.PlainText)
            layout.addWidget(item)
            return item

        header = QHBoxLayout()
        box.addLayout(header)
        label('CardLab  /  Card Testing', 'title', header)
        header.addStretch()
        label('LOCAL AI', 'accent', header)
        self.count = label('', 'muted')
        self.bar = QProgressBar()
        self.bar.setRange(0, TOTAL)
        self.bar.setFixedHeight(8)
        self.bar.setTextVisible(False)
        box.addWidget(self.bar)
        self.preview = label('Webcam preview\n\nStart Test to use your camera or add a photo.', 'preview')
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.preview.setMinimumHeight(110)
        self.prompt = label('', 'prompt')
        self.prompt.setWordWrap(True)
        self.view = label('', 'muted')
        self.state = label('Ready. Keep faces and private details out of frame.', 'accent')
        self.state.setWordWrap(True)
        self.status.connect(self.state.setText)
        controls = QHBoxLayout()
        box.addLayout(controls)

        def button(text, slot, layout=controls):
            item = QPushButton(text)
            item.clicked.connect(slot)
            layout.addWidget(item)
            return item

        self.start = button('Start Test', self.action)
        self.start.setObjectName('primary')
        self.pause = button('Pause', self.stop)
        self.photo = button('Add Photo', self.choose)
        self.export = button('Save && Export ZIP', self.save, box)
        label('AI checks saved photos at export. You choose who receives the ZIP.', 'muted').setWordWrap(True)
        self.refresh()

    def refresh(self):
        rows = self.ds.rows
        self.retry = bool(rows and pending(rows[-1]))
        done = len(rows) - int(self.retry)
        self.bar.setValue(done)
        self.count.setText(f'Testing progress    {done} / {TOTAL}')
        group, index = divmod(done, SHOTS)
        if done < TOTAL:
            self.scene = self.ds.plan[group]
            self.shot = index+1
            cards = '  ·  '.join(map(describe, self.scene['cards'])) or 'No cards in view'
            self.prompt.setText('Please show  •  ' + cards)
            self.view.setText(f"View {self.shot} of 5   /   {self.scene['variations'][index].capitalize()}   /   {self.scene['setting']}")
        else:
            self.prompt.setText('All 200 photos saved')
            self.view.setText('Export your ZIP to finish.')
        free = self.worker is None
        review = self.candidate is not None
        self.start.setText('Confirm & Next'.replace('&','&&') if review else 'Start Test')
        self.start.setEnabled(free and done < TOTAL and (review or self.camera is None))
        self.photo.setEnabled(free and done < TOTAL and self.camera is None and not review)
        self.pause.setText('Retake' if review else 'Pause')
        self.pause.setEnabled(free and (review or self.live))
        self.export.setEnabled(free and done > 0 and not self.retry and not review and self.camera is None)

    def display(self, frame):
        h,w = frame.shape[:2]
        img = QImage(frame.data,w,h,frame.strides[0],QImage.Format_BGR888)
        self.preview.setPixmap(QPixmap.fromImage(img.scaled(self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)))

    def action(self):
        if self.candidate is not None:
            self.confirm()
            return
        self.camera = Camera()
        self.live = True
        self.camera.frame.connect(self.receive)
        self.camera.error.connect(self.failed)
        self.camera.finished.connect(self.released)
        self.state.setText('Opening camera…')
        self.refresh()
        self.camera.start()

    def receive(self, frame):
        if not self.live or self.candidate is not None:
            return
        self.display(frame)
        now = time.monotonic()
        if self.deadline is None:
            self.deadline = now + 5
        left = self.deadline - now
        if left > 0:
            self.state.setText(f'Capturing automatically in {int(left)+1} s. Hold steady.')
        else:
            self.review(frame)

    def review(self, frame):
        self.candidate = frame
        self.display(frame)
        self.state.setText('Check the cards and view. Confirm only if they match.')
        self.refresh()

    def confirm(self):
        n, cards = self.scene['id'], self.scene['cards']
        source = 'webcam' if self.live else 'photo'
        fields = dict(condition=source+' / '+self.view.text(), lighting='unreported',
                      background='unreported', camera_angle='unreported')
        try:
            self.ds.capture(n, self.shot, cards, self.candidate, retake=self.retry)
            self.ds.revise(n, cards, {self.shot: fields})
        except Exception as exc:
            self.refresh()
            QMessageBox.warning(self, 'Could not save', redact(exc))
            return
        self.candidate = self.deadline = None
        self.preview.setText('Photo saved')
        self.state.setText('Saved. Follow the next prompt.')
        if len(self.ds.rows) == TOTAL:
            self.stop()
            self.state.setText('Ready to export your results.')
        self.refresh()

    def stop(self):
        self.deadline = None
        if self.candidate is not None:
            self.candidate = None
            self.preview.setText('Try again')
            self.state.setText('Photo discarded. Follow the current prompt.')
        else:
            self.live = False
            if self.camera:
                self.camera.requestInterruption()
            self.preview.setText('Camera off')
            self.state.setText('Paused. Your confirmed photos are saved.')
        self.refresh()

    def failed(self, message):
        if self.live:
            self.state.setText(message)

    def released(self):
        self.camera = self.deadline = None
        self.live = False
        self.refresh()

    def choose(self):
        path = QFileDialog.getOpenFileName(self, 'Choose the requested view', '', 'Photos (*.jpg *.jpeg *.png *.webp)')[0]
        if path:
            try:
                frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError('Choose a readable photo.')
                self.review(frame)
            except Exception as exc:
                QMessageBox.warning(self, 'Cannot read photo', redact(exc))

    def save(self):
        try:
            download = not find_model()
        except OSError as exc:
            QMessageBox.warning(self, 'Model setup', redact(exc))
            return
        note = 'First use requires a verified 5.5 MB model download from GitHub.\n\n' if download else ''
        note += f'Include all {self.bar.value()} confirmed photos, AI results, timings, random tester ID and device specifications? Nothing is uploaded.'
        if QMessageBox.question(self, 'Export results', note) != QMessageBox.Yes:
            return
        default = Path(QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation))/f'CardLab-Results-{tester_id()}.zip'
        path = QFileDialog.getSaveFileName(self, 'Save results', str(default), 'ZIP (*.zip)')[0]
        if not path:
            return
        self.dest = Path(path)
        if self.dest.suffix.lower() != '.zip':
            self.dest = Path(path+'.zip')
            if self.dest.exists() and QMessageBox.question(self,'Replace file?',str(self.dest)) != QMessageBox.Yes:
                return

        def work():
            if download:
                install_model()
            self.status.emit('Starting local AI…')
            make_zip(self.dest, self.status.emit)

        self.worker = Job(work)
        self.worker.finished.connect(self.finished)
        self.state.setText('Downloading model…' if download else 'Starting local AI…')
        self.refresh()
        self.worker.start()

    def finished(self):
        error = self.worker.failure
        self.worker = None
        self.refresh()
        if error:
            self.state.setText('Export failed. Your photos are saved. Retry when ready.')
            QMessageBox.warning(self, 'Export failed', error)
        else:
            self.state.setText('ZIP saved. Send it back to the test organizer.')
            QMessageBox.information(self,'Test saved',f'Send this file back to the test organizer.\n\n{redact(self.dest.name)}')

    def closeEvent(self, event):
        if self.worker:
            self.state.setText('Please wait for export to finish.')
            event.ignore()
        elif self.camera:
            self.camera.requestInterruption()
            if not self.camera.wait(1500):
                event.ignore()
                self.state.setText('Camera closing. Please close again in a moment.')

