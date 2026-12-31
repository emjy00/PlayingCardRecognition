"""Exercise the portable workflow with no camera, uploads or existing captures."""
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import tester
import collect_dataset
import evaluate
import research


class GuidedTest(unittest.TestCase):
    def test_guided(self):
        app = tester.QApplication.instance() or tester.QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (patch.object(collect_dataset,'DATA',root/'data'),
                  patch.object(research,'DATA',root/'data'),
                  patch.object(research,'ROOT',root),
                  patch.object(evaluate,'ROOT',root)):
                ui = tester.Tester()
                self.assertFalse(ui.export.isEnabled())
                frame = tester.np.zeros((90,120,3),tester.np.uint8)
                ui.live = True
                ui.receive(frame)
                self.assertIsNone(ui.candidate)
                ui.deadline = 0
                ui.receive(frame)
                self.assertIsNotNone(ui.candidate)
                ui.pause.click()
                self.assertFalse(ui.ds.rows)
                ui.deadline = 0
                ui.receive(frame)
                ui.start.click()
                ui.pause.click()
                self.assertFalse(ui.live)
                self.assertEqual(ui.bar.value(),1)
                ui = tester.Tester()
                self.assertEqual(ui.shot,2)
                photo = str(root/'sample.png')
                tester.cv2.imwrite(photo,frame)
                with patch.object(tester.QFileDialog,'getOpenFileName',return_value=(photo,'')):
                    ui.photo.click()
                self.assertFalse(ui.export.isEnabled())
                ui.start.click()
                self.assertTrue(ui.export.isEnabled())
                for i in range(2,200):
                    ui.review(frame+i)
                    ui.start.click()
                    self.assertEqual(ui.bar.value(),i+1)
                self.assertFalse(ui.start.isEnabled())
                self.assertFalse(ui.photo.isEnabled())
                self.assertEqual(len(collect_dataset.covered(ui.ds.rows)),52)
                output = root/'result.zip'
                with (patch.object(tester,'find_model',return_value=True),
                      patch.object(tester.QMessageBox,'question',return_value=tester.QMessageBox.Yes),
                      patch.object(tester.QMessageBox,'information'),
                      patch.object(tester.QMessageBox,'warning') as warning,
                      patch.object(tester.QFileDialog,'getSaveFileName',return_value=(str(output),''))):
                    ui.export.click()
                    self.assertTrue(ui.worker.wait(300000))
                    app.processEvents()
                    warning.assert_not_called()
                    self.assertIsNone(ui.worker)
                with zipfile.ZipFile(output) as z:
                    self.assertIsNone(z.testzip())
                    self.assertEqual(sum(p.startswith('Test_Images/') for p in z.namelist()),200)
                self.assertEqual(len(research.read_zip(output)['frames']),400)
                self.assertEqual(research.combine_reports([output])[-1]['state'],'complete')


if __name__ == '__main__':
    unittest.main()

