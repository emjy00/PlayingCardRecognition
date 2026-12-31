"""Paired CPU comparison on the public split. Alternate order to reduce timing bias."""
import csv
import json
from datetime import datetime

import cv2
import numpy as np

from engine import ROOT, DIGEST, load, recognize, prepare_previews
from evaluate import metrics, write_csv
from public_cards import PublicCards


def benchmark():
    ds = PublicCards()
    with (ds.root / 'annotations.csv').open(encoding='utf8') as source:
        for row, saved in zip(ds.rows, csv.DictReader(source), strict=True):
            if row['sha256'] != saved['sha256'] or row['filename'] != saved['filename']:
                raise ValueError('Unexpected benchmark image')
    model = load()
    modes = ['Direct', 'Full Hybrid', 'Optimized Hybrid']
    batches = {key: [] for key in modes}
    for key in modes:
        recognize(model, np.zeros((416,416,3),np.uint8),
                  'Baseline' if key == 'Direct' else 'Hybrid', render=False)
    for i, row in enumerate(ds.rows):
        frame = cv2.imread(str(ds.root / 'images' / row['filename']))
        truth = set(json.loads(row['ground_truth']))
        order = modes[i%3:] + modes[:i%3]
        for key in order if i%2 == 0 else reversed(order):
            result = recognize(model, frame, 'Baseline' if key == 'Direct' else 'Hybrid',
                               render=False, exhaustive=key == 'Full Hybrid')
            found = set(result['cards'])
            batches[key].append(dict(mode=key, filename=row['filename'], truth=row['ground_truth'],
                identities=json.dumps(sorted(found)), exact=int(found==truth), tp=len(found & truth),
                fp=len(found-truth), fn=len(truth-found), unknown=result['unknown'],
                passes=result['passes'], ms=result['ms'], inference=result['inference']))
        if (i+1)%50 == 0:
            print(i+1, flush=True)
    out = ROOT / 'results' / datetime.now().strftime('speed_%Y%m%d_%H%M%S')
    out.mkdir(parents=True)
    summary = []
    for key, batch in batches.items():
        times = [r['ms'] for r in batch]
        summary.append(dict(mode=key, **metrics(batch), p95_ms=np.percentile(times,95),
                            total_seconds=sum(times)/1000, passes=sum(r['passes'] for r in batch)))
        print(summary[-1])
    write_csv(out/'timings.csv', [row for batch in batches.values() for row in batch])
    write_csv(out/'speed.csv', summary)
    changed = [a['filename'] for a,b in zip(*list(batches.values())[1:])
               if a['identities'] != b['identities']]
    (out/'run.json').write_text(json.dumps(dict(checkpoint=DIGEST, size=640, threshold=.5,
                                     changed_identities=changed), indent=2))
    print(out.relative_to(ROOT), 'Changed identity sets:',len(changed))
    for passes in sorted({r['passes'] for r in batches[modes[-1]]}):
        sample = next(r for r in batches[modes[-1]] if r['passes']==passes)
        frame = cv2.imread(str(ds.root/'images'/sample['filename']))
        result = recognize(model, frame, 'Hybrid')
        prepare_previews(frame, result)
        assert result['image'].shape == frame.shape and result['edges'].shape == frame.shape[:2]
        assert sorted(result['cards']) == json.loads(sample['identities'])
        print('Preview OK', passes, 'passes', len(result['crops']), 'crops')


if __name__ == '__main__':
    benchmark()
