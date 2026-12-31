"""Headless smoke test. Uses disposable captures and never starts a camera."""
import json
import tempfile
import zipfile
from pathlib import Path


def run():
    import desktop
    import numpy as np
    import collect_dataset as collector
    import evaluate
    import research
    from workspace import ASSETS
    from engine import MODEL
    from exchange import install_model
    from PySide6.QtCore import QTimer
    from tasks import Task

    app = desktop.QApplication([])
    app.setStyleSheet((ASSETS/'src/theme.qss').read_text(encoding='utf8'))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        evaluate.ROOT = research.ROOT = root
        collector.DATA = research.DATA = root/'data'
        desktop.RESULTS = root/'results'
        win = desktop.Window()
        win.show()
        app.processEvents()
        assert win.tabs.count()==(5 if win.manager else 4) and not win.exchange.images.isChecked()
        bad = root/'bad.pt'
        bad.write_bytes(b'invalid')
        try:
            install_model(bad)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid weights were accepted')
        if not MODEL.is_file():
            raise RuntimeError('Import the verified checkpoint first.')
        ds = collector.Dataset('test')
        for i in [1,11,21,35,40]:
            scene = ds.plan[i-1]
            ds.capture(i,1,scene['cards'],np.full((240,320,3), i*5, dtype=np.uint8))
            ds.revise(i,scene['cards'],{1:collector.suggested_conditions(scene,1)})
        assert len(collector.Dataset('test',inspect=True).rows)==5
        task = Task('study',{},split='test',partial=True)
        received, errors = [], []
        task.report.connect(received.append)
        task.error.connect(errors.append)
        task.finished.connect(app.quit)
        task.start()
        app.exec()
        task.wait()
        app.processEvents()
        if errors or not received:
            raise RuntimeError(str(errors))
        folder = Path(received[0])
        win.reload_reports()
        assert win.history.currentText()==folder.name
        report, photos = root/'report.zip', root/'photos.zip'
        research.export_report(folder,report)
        research.export_report(folder,photos,True)
        with zipfile.ZipFile(report) as z:
            assert not any(f.startswith('Test_Images/') for f in z.namelist())
            assert b'../../data/' not in z.read('Report.html')
        with zipfile.ZipFile(photos) as z:
            assert len([f for f in z.namelist() if f.startswith('Test_Images/')])==5
        a = research.combine_reports([report,photos])
        assert len(a)==4 and a[-1]['frames']==5
        doc = research.read_zip(report)
        doc['tester']='123456789abcdef0'
        second = root/'second.zip'
        with zipfile.ZipFile(second,'w') as z:
            z.writestr('cardlab.json', json.dumps(doc))
        rows = research.combine_reports([report,second])
        assert len(rows)==6 and rows[-1]['frames']==10
        win.exchange.display(rows)
        assert 'Combined' in win.exchange.dashboard.toPlainText()
        assert b'Combined' in research.csv_bytes(rows)
        doc['frames'].pop()
        with zipfile.ZipFile(second,'w') as z:
            z.writestr('cardlab.json', json.dumps(doc))
        try:
            research.read_zip(second)
        except ValueError:
            pass
        else:
            raise AssertionError('Malformed ZIP accepted')
        win.close()

