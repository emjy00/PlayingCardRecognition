"""Exercise desktop photo collection without a camera or real dataset."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import desktop
import collect_dataset
import research


class DatasetPhotoTest(unittest.TestCase):
    def test_add_photo(self):
        app = desktop.QApplication.instance() or desktop.QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (patch.object(collect_dataset, "DATA", root / "data"),
                  patch.object(research, "ROOT", root),
                  patch.object(desktop, "RESULTS", root / "results"),
                  patch.object(desktop.QFileDialog, "getOpenFileName") as choose,
                  patch.object(desktop.QMessageBox, "warning") as warning):
                win = desktop.Window()
                self.addCleanup(win.close)
                win.tabs.setCurrentIndex(1)
                win.show()
                app.processEvents()
                self.assertTrue(win.photo_btn.isVisible())
                self.assertTrue(win.collect_btn.isEnabled())
                self.assertFalse(win.capture_btn.isEnabled())
                choose.return_value = ("", "")
                win.photo_btn.click()
                path = root / "private-♥.png"
                choose.return_value = (str(path), "")
                path.write_bytes(b"invalid")
                win.photo_btn.click()
                warning.assert_called_once()
                warning.reset_mock()
                image = desktop.np.full((240, 320, 3), 122, desktop.np.uint8)
                path.write_bytes(desktop.cv2.imencode(".png", image)[1].tobytes())
                with patch.object(desktop.QDialog, "exec", return_value=0):
                    win.photo_btn.click()
                self.assertFalse(win.ds.rows)
                for split in ("pilot", "test"):
                    win.split.setCurrentText(split)
                    with patch.object(desktop.QDialog, "exec", return_value=1):
                        win.photo_btn.click()
                    warning.assert_not_called()
                    self.assertIsNone(win.task)
                    self.assertEqual(win.shot, 2)
                    row, = collect_dataset.Dataset(split, inspect=True).rows
                    self.assertTrue(row["condition"].startswith("photo / "))
                    self.assertNotIn("private", str(row))
                    stored = desktop.cv2.imread(str(win.ds.root / "images" / row["filename"]))
                    desktop.np.testing.assert_array_equal(stored, image)
                    win.busy(True)
                    self.assertFalse(win.photo_btn.isEnabled())
                    win.busy(False)
                    self.assertTrue(win.photo_btn.isEnabled())
                    # Feed the next shot through the live camera preview and capture button.
                    from types import SimpleNamespace
                    frame = image + 10
                    win.task = SimpleNamespace(job="collect", path=None, latest=(frame, [], 0))
                    try:
                        win.refresh()
                        self.assertTrue(win.capture_btn.isEnabled())
                        with patch.object(desktop.QDialog, "exec", return_value=1):
                            win.capture_btn.click()
                    finally:
                        win.task = None
                    warning.assert_not_called()
                    self.assertEqual(win.shot, 3)
                    first, second = collect_dataset.Dataset(split, inspect=True).rows
                    self.assertEqual(first, row)
                    self.assertFalse(second["condition"].startswith("photo / "))
                    stored = desktop.cv2.imread(str(win.ds.root / "images" / second["filename"]))
                    desktop.np.testing.assert_array_equal(stored, frame)
