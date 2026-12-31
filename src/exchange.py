"""Report and model setup controls for the desktop application."""
from privacy import redact
from html import escape
from pathlib import Path
import hashlib
import requests

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (QCheckBox, QFileDialog, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QTextBrowser, QVBoxLayout, QWidget)
from engine import MODEL, DIGEST
from research import export_report, combine_reports, csv_bytes, tester_id

SOURCE = 'https://raw.githubusercontent.com/alexthecreatorg/playing-card-detector/36bd872292a6ccfc90e049a34ee87c6d9015d01c/best.pt'


def install_model(path=None):
    if path:
        raw = Path(path).read_bytes()
    else:
        response = requests.get(SOURCE, timeout=(10,90))
        response.raise_for_status()
        raw = response.content
    if hashlib.sha256(raw).hexdigest()!=DIGEST:
        raise ValueError('The checkpoint did not match the expected SHA-256. Nothing was installed.')
    MODEL.parent.mkdir(exist_ok=True, parents=True)
    tmp = MODEL.with_suffix('.download')
    tmp.write_bytes(raw)
    tmp.replace(MODEL)


class Job(QThread):
    def __init__(self, work):
        super().__init__()
        self.work = work
        self.failure = None
        self.value = None

    def run(self):
        try:
            self.value = self.work()
        except Exception as exc:
            self.failure = redact(exc) or type(exc).__name__


class Exchange(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.job = None
        self.combined = []
        self.tester = tester_id()
        body = QVBoxLayout(self)
        body.setSpacing(12)

        def row(*items):
            line = QHBoxLayout()
            for item in items:
                if item is None:
                    line.addStretch()
                else:
                    line.addWidget(item)
            body.addLayout(line)

        def action(title, handler, primary=False):
            btn = QPushButton(title)
            btn.clicked.connect(handler)
            if primary:
                btn.setObjectName('primary')
            return btn

        title = QLabel('Research testing')
        title.setObjectName('title')
        row(title,None,QLabel('Tester   '+self.tester))
        self.model_status = QLabel()
        self.update_model()
        row(self.model_status,None,action('Import best.pt',self.local_model),
            action('Download model',self.download))
        helptext = QLabel('1. Choose Pilot for 25 practice shots or Test for the 200-shot study. '
                          'Place the requested cards, capture and confirm the actual identities and conditions. '
                          'Stop the camera before evaluation. Progress saves locally.\n'
                          '2. Run the 640 px comparison on reviewed shots. Short trials are marked partial. '
                          'For live FPS, first run each pipeline in Recognition for at least 10 timed frames and press Stop.\n'
                          '3. Export the selected run and send the ZIP to the researcher. Nothing uploads automatically.')
        helptext.setWordWrap(True)
        body.addWidget(helptext)
        row(action('Pilot · 25',lambda:self.collect('pilot')),action('Test · 200',lambda:self.collect('test'),True),
            action('Evaluate reviewed shots',self.evaluate),None)
        self.selected = QLabel()
        self.selected.setWordWrap(True)
        body.addWidget(self.selected)
        self.images = QCheckBox('Include original camera PNGs')
        row(self.images,None,action('Choose another run',lambda:win.tabs.setCurrentIndex(2)),
            action('Export report ZIP',self.export,True))
        privacy = QLabel('Default ZIP includes random tester ID, typed conditions, labels, predictions, timing, '
                         'CPU, RAM, OS and camera resolution. Leave names and personal details out of labels.')
        privacy.setObjectName('muted')
        privacy.setWordWrap(True)
        body.addWidget(privacy)
        self.save = action('Save combined CSV',self.save_combined)
        self.save.setEnabled(False)
        row(QLabel('Cross-device comparison'),None,action('Import report ZIPs',self.import_reports),self.save)
        self.dashboard = QTextBrowser()
        self.dashboard.setText('Select multiple ZIPs together. Complete and partial trials, settings and splits are grouped separately.')
        body.addWidget(self.dashboard,1)
        self.refresh()
        win.history.currentTextChanged.connect(self.refresh)
        win.split.currentTextChanged.connect(self.refresh)

    def update_model(self):
        ok = MODEL.is_file() and hashlib.sha256(MODEL.read_bytes()).hexdigest()==DIGEST
        self.model_status.setText('Model verified   ·   Ready offline' if ok else 'Set up the model once before recognition')
        self.win.model_badge.setText('●   Local CPU' if ok else 'Model setup needed')

    def refresh(self):
        self.selected.setText('Collection   '+self.win.split.currentText()+'   ·   '+self.win.count.text()
                              +'     |     Selected report   '+(self.win.history.currentText() or 'None yet'))

    def collect(self, split):
        self.win.split.setCurrentText(split)
        self.win.tabs.setCurrentIndex(1)

    def evaluate(self):
        win = self.win
        if not win.ds.rows or win.ds.issues:
            QMessageBox.information(self,'Research','Capture and review at least one shot first.')
            return
        win.target.setCurrentText(win.split.currentText())
        win.tabs.setCurrentIndex(2)
        win.toggle('study',partial=True)

    def launch(self, work, done, message):
        self.job = Job(work)
        self.callback = done
        self.job.finished.connect(self.finished)
        self.win.tabs.setEnabled(False)
        self.win.settings_btn.setEnabled(False)
        self.win.status.setText(message)
        self.job.start()

    def finished(self):
        job, self.job = self.job, None
        self.win.tabs.setEnabled(True)
        self.win.settings_btn.setEnabled(True)
        self.win.status.setText('Ready   ·   Camera off')
        job.deleteLater()
        if job.failure:
            QMessageBox.warning(self,'CardLab',job.failure)
        else:
            self.callback(job.value)

    def local_model(self):
        path,_ = QFileDialog.getOpenFileName(self,'Select an authorized checkpoint','','Model (*.pt)')
        if path:
            self.launch(lambda:install_model(path),lambda _:self.update_model(),'Verifying model…')

    def download(self):
        if QMessageBox.question(self,'Download checkpoint',
                'Download best.pt (5.5 MB) from alexthecreatorg/playing-card-detector on GitHub? '
                'Use only if authorized. The file is checked against the project SHA-256. '
                'No camera or test data is sent.') == QMessageBox.Yes:
            self.launch(install_model,lambda _:self.update_model(),'Downloading and verifying checkpoint…')

    def export(self):
        name = self.win.history.currentText()
        if not name.startswith(('pilot_', 'test_')):
            QMessageBox.information(self,'Reports','Evaluate a pilot or test collection first.')
            return
        include = self.images.isChecked()
        if include and QMessageBox.question(self,'Include camera images?',
            'Anyone with the ZIP can see the complete camera frames, including people and surroundings. Include them?',
            QMessageBox.Yes|QMessageBox.No,QMessageBox.No)!=QMessageBox.Yes:
            return
        path,_=QFileDialog.getSaveFileName(self,'Save offline report',f'CardLab_{self.tester}_{name}.zip','Reports (*.zip)')
        if path:
            from workspace import ROOT
            self.images.setChecked(False)
            self.launch(lambda:export_report(ROOT/'results'/name,path,include),
                        lambda _:QMessageBox.information(self,'Report saved',redact(Path(path).name)),'Writing ZIP…')

    def import_reports(self):
        paths,_=QFileDialog.getOpenFileNames(self,'Select all reports to compare','','Reports (*.zip)')
        if paths:
            self.launch(lambda:combine_reports(paths),self.display,'Validating and combining reports…')

    def display(self, rows):
        self.combined=rows
        self.save.setEnabled(bool(rows))
        text='<table cellpadding="5"><tr>'+''.join('<th>'+s+'</th>' for s in [
            'Tester','Study','Config','Mode','N','Exact','F1','Precision','Recall','Median','Live FPS','CPU / RAM','Resolution'])+'</tr>'
        for r in rows:
            cells=[r['tester'],r['split']+' '+r['state'],r['config'][:6],r['mode'],r['frames'],
                   *[f"{r[k]:.1%}" for k in ('exact','f1','precision','recall')],f"{r['median_ms']:.1f} ms",
                   f"{float(r['live_fps']):.1f}" if r['live_fps'] else '—',
                   f"{r['cpu']} / {r['ram_gb']} GB" if r['cpu'] else '',r['resolution']]
            text+='<tr>'+''.join('<td>'+escape(str(c))+'</td>' for c in cells)+'</tr>'
        self.dashboard.setHtml(text+'</table>')

    def save_combined(self):
        path,_=QFileDialog.getSaveFileName(self,'Save combined metrics','CardLab_combined.csv','CSV (*.csv)')
        if path:
            try:
                Path(path).write_bytes(csv_bytes(self.combined))
                self.win.status.setText('Saved '+redact(Path(path).name))
            except OSError as exc:
                QMessageBox.warning(self,'Save failed',redact(exc))

