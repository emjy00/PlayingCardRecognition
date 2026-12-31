"""Offline report exchange. Imports read bounded JSON only, never extract an archive."""
import csv
import hashlib
import io
import json
import math
import os
import platform
import re
import tempfile
import uuid
import zipfile
from collections import defaultdict
from html import escape
from pathlib import Path
import psutil

from collect_dataset import DATA, DECK, FIELDS, TARGETS, generate_plan, validate_cards, image_id
from engine import ROOT, DIGEST
from evaluate import metrics

MODES = ('Baseline', 'Hybrid')
SCHEMA = 'cardlab-research-1'
MAX_JSON = 4_000_000


def tester_id():
    path = ROOT / 'tester.id'
    if not path.exists():
        path.write_text(uuid.uuid4().hex[:16], encoding='ascii')
    value = path.read_text(encoding='ascii').strip()
    if not re.fullmatch('[a-f0-9]{16}', value):
        raise ValueError('Invalid local tester ID')
    return value


def machine():
    cpu = platform.processor()
    if os.name == 'nt':
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
                cpu = winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
        except OSError:
            pass
    return dict(cpu=cpu, ram_gb=round(psutil.virtual_memory().total/2**30, 1),
                logical_cores=os.cpu_count(), os=platform.system()+' '+platform.release())


def live_stats():
    path = ROOT / 'results/live.jsonl'
    latest = {}
    if path.exists():
        for line in path.read_text(encoding='utf8').splitlines():
            try:
                entry = json.loads(line)
                if entry['pipeline'] in MODES and entry['size'] == 640 and entry['frames'] >= 10:
                    latest[entry['pipeline']] = dict(fps=entry['fps'], frames=entry['frames'],
                                                     resolution=entry['shape'][:2][::-1])
            except (KeyError, ValueError, TypeError):
                continue
    return latest


def csv_bytes(rows, fields=None):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]), extrasaction='ignore')
    writer.writeheader()
    for row in rows:
        writer.writerow({k: ("'" + v if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@')) else v)
                         for k,v in row.items()})
    return stream.getvalue().encode('utf-8-sig')


def validate(doc):
    if doc['schema'] != SCHEMA or doc['checkpoint'] != DIGEST:
        raise ValueError('Incompatible report or checkpoint')
    if not re.fullmatch('[a-f0-9]{16}', doc['tester']):
        raise ValueError('Invalid tester ID')
    split = doc['split']
    if split not in TARGETS:
        raise ValueError('Only labelled pilot and test reports are supported')
    system = doc['system']
    if not isinstance(system['cpu'], str) or len(system['cpu']) > 200 or not 0 < float(system['ram_gb']) < 100000:
        raise ValueError('Invalid device information')
    for mode, live in doc['live'].items():
        if mode not in MODES or not 0 < float(live['fps']) < 100000:
            raise ValueError('Invalid FPS')
    plan = generate_plan(split)['arrangements']
    expected = {image_id(split,s['id'],i):s for s in plan for i in range(1,6)}
    seen, labels, groups = set(), {}, {}
    scores = defaultdict(list)
    for row in doc['frames']:
        key, mode = row['image_id'], row['mode']
        if key not in expected or mode not in MODES or (key,mode) in seen or int(row['size']) != 640:
            raise ValueError('Unexpected or duplicate prediction')
        seen.add((key,mode))
        scene = expected[key]
        raw = json.loads(row['truth'])
        validate_cards(raw, len(scene['cards']))
        truth = set(raw)
        if groups.setdefault(scene['id'],truth) != truth or row['scene'] != scene['scene']:
            raise ValueError('Inconsistent scene labels')
        conditions = tuple(row[k] for k in FIELDS)
        if any(not isinstance(v,str) or not v.strip() or len(v)>500 for v in conditions):
            raise ValueError('Invalid scene conditions')
        if labels.setdefault(key,conditions) != conditions:
            raise ValueError('Mismatched conditions')
        predicted = json.loads(row['predictions'])
        if not isinstance(predicted,dict) or set(predicted)-set(DECK) or any(
                not 0 <= float(v) <= 1 for v in predicted.values()):
            raise ValueError('Invalid card predictions')
        found = set(predicted)
        ms, inference = float(row['ms']), float(row['inference'])
        if not 0 < ms < 3600000 or not 0 <= inference <= ms:
            raise ValueError('Invalid frame timing')
        scores[mode].append(dict(tp=len(found & truth), fp=len(found-truth), fn=len(truth-found),
                                 exact=int(found==truth), ms=ms, inference=inference, unknown=0))
    if not labels or len(seen) != 2*len(labels):
        raise ValueError('Both modes must cover the same frames')
    if len(labels)==TARGETS[split] and split=='test' and set().union(*groups.values()) != set(DECK):
        raise ValueError('Missing test identities')
    return scores


def export_report(folder, destination, include_images=False):
    meta = json.loads((folder/'settings.json').read_text())
    if meta['split'] not in TARGETS or meta['sizes'] != [640]:
        raise ValueError('Select a pilot or test comparison at 640 px.')
    with (folder/'frames.csv').open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    split = meta['split']
    doc = dict(schema=SCHEMA, tester=tester_id(), split=split, checkpoint=meta['checkpoint'],
               system=meta['system'], live=meta['live'], frames=rows, settings=meta['settings'],
               hybrid=meta['hybrid'], run=folder.name)
    scores = validate(doc)
    raw = json.dumps(doc, ensure_ascii=False).encode('utf8')
    if len(raw)>MAX_JSON:
        raise ValueError('Report annotations exceed the supported size.')
    summary = [dict(mode=m, **metrics(scores[m])) for m in MODES]
    errors = [r for r in rows if r['missed'] or r['extra'] or int(r['unknown'])]
    count = len(scores['Hybrid'])
    status = 'Complete' if count==TARGETS[split] else 'Partial'
    text = (folder/'report.html').read_text(encoding='utf8')
    text = text.replace('<h1>',f'<p>{status} · {count}/{TARGETS[split]} · Tester {doc["tester"]}</p><h1>',1)
    if include_images:
        text = text.replace(f'../../data/{split}/images/', 'Test_Images/')
    else:
        text = re.sub(r'<a href="\.\./\.\./data/[^"]*">([^<]*)</a>', r'\1', text)
    text += '<h2>Device and last live runs</h2><pre>'+escape(json.dumps(
        dict(system=doc['system'],live=doc['live']), indent=2))+'</pre>'
    text += '<p>Live FPS uses the last stopped session per pipeline with at least 10 timed frames. Empty means unmeasured.</p>'
    destination = Path(destination)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
            z.writestr('cardlab.json',raw)
            z.writestr('Report.html',text)
            z.writestr('Summary.csv',csv_bytes(summary))
            z.writestr('frames.csv',csv_bytes(rows))
            z.writestr('Errors.csv',csv_bytes(errors,list(rows[0])))
            z.writestr('Performance.csv',csv_bytes(rows,['image_id','mode','resolution','ms','inference','passes','read_ms']))
            z.writestr('System_Specifications.json',json.dumps(dict(**doc['system'],live=doc['live']),indent=2))
            z.write(folder/'comparison.png','comparison.png')
            z.write(folder/'settings.json','settings.json')
            with (folder/'breakdown.csv').open(encoding='utf8') as f:
                z.writestr('breakdown.csv',csv_bytes(list(csv.DictReader(f))))
            if include_images:
                for row in rows:
                    if row['mode']!='Baseline':
                        continue
                    name = row['filename']
                    if not re.fullmatch(r'[A-Za-z0-9_]+\.png',name):
                        raise ValueError('Unexpected image filename')
                    path = DATA/split/'images'/name
                    if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest()!=row['image_hash']:
                        raise ValueError('Capture changed. Rerun the comparison.')
                    z.write(path,'Test_Images/'+name,compress_type=zipfile.ZIP_STORED)
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)


def read_zip(path):
    with zipfile.ZipFile(path) as z:
        if len(z.infolist())>220 or z.namelist().count('cardlab.json')!=1:
            raise ValueError('Expected a CardLab report ZIP')
        info = z.getinfo('cardlab.json')
        if info.file_size > MAX_JSON:
            raise ValueError('Report is too large')
        with z.open(info) as stream:
            doc=json.loads(stream.read(MAX_JSON+1))
    validate(doc)
    return doc


def combine_reports(paths):
    reports = {}
    for path in paths:
        doc = read_zip(path)
        key = doc['tester'], doc['split']
        if key in reports:
            if reports[key] == doc:
                continue
            raise ValueError('Choose just one run per tester per split. Multiple runs would repeat frames.')
        reports[key] = doc
    pooled = defaultdict(list)
    results = []
    for (tester,split), doc in reports.items():
        scores = validate(doc)
        state = 'complete' if len(scores['Hybrid'])==TARGETS[split] else 'partial'
        config = json.dumps([doc['hybrid'],doc['settings']],sort_keys=True)
        config_id = hashlib.sha256(config.encode()).hexdigest()[:12]
        for mode in MODES:
            pooled[split,state,config_id,mode].extend(scores[mode])
            results.append(dict(tester=tester, split=split, state=state, config=config_id,
                cpu=doc['system']['cpu'],ram_gb=float(doc['system']['ram_gb']),
                resolution=', '.join(sorted(set(str(r['resolution']) for r in doc['frames']))),
                mode=mode,live_fps=doc['live'].get(mode,{}).get('fps',''), **metrics(scores[mode])))
    for (split,state,config_id,mode), batch in pooled.items():
        results.append(dict(tester='Combined',split=split,state=state,config=config_id,cpu='',ram_gb='',
                            resolution='',mode=mode,live_fps='',**metrics(batch)))
    return results

