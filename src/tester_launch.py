from privacy import redact
import multiprocessing
import os
import sys
import tempfile
import traceback
from pathlib import Path


def main():
    import workspace
    root = Path(os.environ['LOCALAPPDATA'])/'CardLabTester'
    root.mkdir(parents=True, exist_ok=True)
    diagnostic = '--self-test' in sys.argv
    if diagnostic:
        temp = tempfile.TemporaryDirectory(dir=root, ignore_cleanup_errors=True)
        workspace.ROOT = Path(temp.name)
    else:
        workspace.ROOT = root
    os.environ['YOLO_CONFIG_DIR'] = str(workspace.ROOT/'config')
    os.environ['MPLCONFIGDIR'] = str(workspace.ROOT/'matplotlib')
    try:
        from tester import Tester, QApplication, find_model, make_zip, np, QMessageBox
        app = QApplication([])
        win = Tester()
        if not diagnostic:
            win.show()
            return app.exec()
        app.processEvents()
        win.grab().save(str(root/'preview.jpg'), 'JPG', 96)
        if (root/'models/best.pt').is_file():
            from exchange import install_model
            install_model(root/'models/best.pt')
        assert find_model()
        win.review(np.zeros((480,640,3),np.uint8))
        win.stop()
        assert not win.ds.rows
        win.review(np.full((480,640,3),190,np.uint8))
        win.confirm()
        resumed = Tester()
        assert resumed.bar.value() == 1
        make_zip(root/'sample.zip', lambda s: None)
        from research import combine_reports
        combine_reports([root/'sample.zip'])
        (root/'diagnostic.txt').write_text('OK', encoding='utf8')
        return 0
    except Exception:
        (root/('diagnostic.txt' if diagnostic else 'startup-error.log')).write_text(redact(traceback.format_exc()), encoding='utf8')
        if not diagnostic:
            raise RuntimeError('Startup failed. See startup-error.log') from None
        return 1


if __name__ == '__main__':
    multiprocessing.freeze_support()
    sys.exit(main())

