"""Time optimized Hybrid 640 and OpenVINO on the identical public frames."""
import csv
import json
from datetime import datetime
from time import perf_counter
import torch
import numpy as np
import cv2
import openvino as ov
from public_cards import PublicCards
from engine import ROOT, DIGEST, load, recognize
from accelerate640 import FP32
from evaluate import metrics, write_csv


def compare():
    ds = PublicCards()
    with (ds.root/'annotations.csv').open(encoding='utf8') as f:
        for saved, row in zip(csv.DictReader(f), ds.rows, strict=True):
            if any(saved[k]!=row[k] for k in ['filename','sha256','ground_truth']):
                raise ValueError("Dataset changed")
    base = load()
    start = perf_counter()
    fast = FP32(base)
    setup = perf_counter()-start
    threads = torch.get_num_threads()
    modes = ['PyTorch','OpenVINO','OpenVINO batch']
    out = ROOT/'results'/datetime.now().strftime('fps640_%Y%m%d_%H%M%S')
    out.mkdir(parents=True)
    print(out.relative_to(ROOT),flush=True)
    runs = {key:{} for key in modes}
    warm = {}
    for key in modes:
        start = perf_counter()
        wrapper = base if key=='PyTorch' else fast
        fast.batch = key.endswith('batch')
        torch.set_num_threads(threads if wrapper is base else 1)
        for h,w in [(416,416),(640,540)]:
            image = np.zeros((h,w,3),np.uint8)
            wrapper.predict([image,image] if fast.batch and h==w else image,
                            imgsz=640,conf=.2,device='cpu',verbose=False)
        warm[key] = perf_counter()-start
    for i in range(0,len(ds.rows),10):
        # Rotate the order of ten-frame blocks to distribute changes in machine load.
        j = (i//10)%3
        order = modes[j:] + modes[:j]
        for key in order:
            wrapper = base if key=='PyTorch' else fast
            fast.batch = key.endswith('batch')
            torch.set_num_threads(threads if wrapper is base else 1)
            for row in ds.rows[i:i+10]:
                frame = cv2.imread(str(ds.root/'images'/row['filename']))
                r = recognize(wrapper,frame,'Hybrid',size=640,render=False)
                predicted = set(r['cards'])
                actual = set(json.loads(row['ground_truth']))
                runs[key][row['filename']] = dict(mode=key,filename=row['filename'],truth=row['ground_truth'],
                    predictions=json.dumps(r['cards']),exact=int(predicted==actual),
                    tp=len(predicted&actual),fp=len(predicted-actual),fn=len(actual-predicted),
                    unknown=r['unknown'],passes=r['passes'],ms=r['ms'],inference=r['inference'])
        if (i+10)%40==0:
            print(i+10,[(k,round(np.median([r['ms'] for r in v.values()])),sum(
                set(json.loads(r['predictions']))!=set(json.loads(runs['PyTorch'][n]['predictions']))
                for n,r in v.items())) for k,v in runs.items()],flush=True)
    torch.set_num_threads(threads)
    summaries=[]
    for key, group in runs.items():
        rows=list(group.values())
        times=[r['ms'] for r in rows]
        changed=[n for n,r in group.items() if set(json.loads(r['predictions']))!=
                 set(json.loads(runs['PyTorch'][n]['predictions']))]
        summaries.append(dict(mode=key,**metrics(rows),p95_ms=np.percentile(times,95),
                         seconds=sum(times)/1000, fps=1000*len(times)/sum(times),changed=len(changed)))
        print(summaries[-1],flush=True)
    write_csv(out/'frames.csv',[r for v in runs.values() for r in v.values()])
    write_csv(out/'comparison.csv',summaries)
    (out/'settings.json').write_text(json.dumps(dict(checkpoint=DIGEST,openvino=ov.__version__,
        torch=torch.__version__,numpy=np.__version__,cpu=fast.core.get_property('CPU','FULL_DEVICE_NAME'),
        torch_threads=threads,openvino_threads=fast.threads,preprocessing_threads=1,
        setup_seconds=setup,warmup_seconds=warm,size=640,confidence=.5),indent=2))


if __name__=='__main__':
    compare()
