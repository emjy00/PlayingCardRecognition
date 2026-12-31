"""Exercise complete guided studies using disposable synthetic fixtures."""
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import collect_dataset as collect
import evaluate
import research


class FakeModel:
    def predict(self, *args, **kwargs):
        return []


class ResearchTests(unittest.TestCase):
    def test_full_collection_and_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with (patch.object(collect,'DATA',root/'data'),
                  patch.object(research,'DATA',root/'data'),
                  patch.object(research,'ROOT',root),
                  patch.object(evaluate,'ROOT',root),
                  patch.object(evaluate,'load',return_value=FakeModel())):
                ds=collect.Dataset('test')
                for scene in ds.plan:
                    i=scene['id']
                    for shot in range(1,6):
                        ds.capture(i,shot,scene['cards'],np.full((24,32,3),i,np.uint8))
                    ds.revise(i,scene['cards'],{j: collect.suggested_conditions(scene,j) for j in range(1,6)})
                self.assertEqual(collect.progress('test',ds.rows)['completed_arrangements'],40)
                self.assertEqual(len(collect.covered(ds.rows)),52)
                def predict(model,img,mode,**kwargs):
                    labels=ds.plan[int(img[0,0,0])-1]['cards']
                    cards=dict.fromkeys(labels,.9) if mode=='Hybrid' else {}
                    return dict(cards=cards,ms=20,inference=15,passes=2,unknown=0)
                with patch.object(evaluate,'recognize',predict):
                    folder=evaluate.evaluate('test',{},notify=lambda _:None)
                report=root/'test.zip'
                research.export_report(folder,report)
                with zipfile.ZipFile(report) as z:
                    self.assertFalse(any(n.startswith('Test_Images') for n in z.namelist()))
                    self.assertEqual(len(json.loads(z.read('cardlab.json'))['frames']),400)
                    self.assertNotIn(str(root),z.read('cardlab.json').decode())
                summary=research.combine_reports([report,report])
                self.assertEqual(len(summary),4)
                self.assertEqual(summary[-1]['frames'],200)
                self.assertEqual(summary[-1]['exact'],1.)
                self.assertEqual(summary[-2]['exact'],.05)
                self.assertEqual(summary[-1]['state'],'complete')

    def test_ignore_attachment_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive=Path(tmp)/'bad.zip'
            with zipfile.ZipFile(archive,'w') as z:
                z.writestr('../unrelated.txt','ignore')
            with self.assertRaises(ValueError):
                research.read_zip(archive)
            self.assertFalse((Path(tmp)/'unrelated.txt').exists())

    def test_csv_text(self):
        self.assertIn(b"'=1+1", research.csv_bytes([{'condition':'=1+1'}]))

