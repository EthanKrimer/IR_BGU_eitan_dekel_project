"""Golden outputs of the engine on the full data, to prove that speed changes
leave every result unchanged (not a pytest file: it needs data/full).

  IR_DATA_DIR=$PWD/data/full ../.venv/bin/python tests/golden.py dump   # before a change
  IR_DATA_DIR=$PWD/data/full ../.venv/bin/python tests/golden.py check  # after it

Dumps, for every query in ir_project_skeleton/queries_train.json:
  search (under several configs), search_body, search_title, search_anchor
  -> exact (id, title) lists, compared exactly (sha256 of the JSON + length);
  Engine.candidates(query, cfg) -> pool rows (exact) and every signal
  (exact, or within --tol, reported);
plus get_pagerank / get_pageview on a fixed id list (known, unknown, bad).

The configs are frozen in the golden file (the default one is a snapshot of
SEARCH_CONFIG at dump time), so later edits of engine/config.py do not make
the check fail; `check` runs the frozen configs.
"""
import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

FP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FP))
from engine.config import SEARCH_CONFIG  # noqa: E402
from engine.core import SIGNALS, Engine  # noqa: E402

OUT = FP / 'data' / 'golden'
QUERIES = json.loads((FP / 'ir_project_skeleton' / 'queries_train.json').read_text())
IDS = [27633, '27633', 12, 25, 39, 290, 303, 1000, 999999999, -5, 0, 'x', None, 3.0, 2.5,
       True, 70000000, 2 ** 40, 69999999, 18938265, 5043734, 4147553]


def configs():
  default = copy.deepcopy(SEARCH_CONFIG)
  default.pop('expand', None)
  return {
    'default': default,
    'unstemmed': dict(default, stem=False),
    'distinct': dict(default, title_mode='distinct', anchor_mode='distinct'),
    'small_pool': dict(default, pool_size=50, b=0.3, anchor_b=0.0),
  }


def digest(res):
  b = json.dumps(res, ensure_ascii=False).encode('utf-8')
  return {'n': len(res), 'sha256': hashlib.sha256(b).hexdigest(), 'head': res[:5]}


def collect(eng, cfgs):
  out, arrays, t0 = {'queries': {}}, {}, time.time()
  for qi, q in enumerate(QUERIES):
    r = {'body': digest(eng.search_body(q)),
         'title': digest(eng.search_title(q)),
         'anchor': digest(eng.search_anchor(q))}
    for name, cfg in cfgs.items():
      r['search:' + name] = digest(eng.search(q, cfg))
      c = eng.candidates(q, cfg)
      arrays[f'{name}|{qi}|rows'] = np.asarray(c.rows)
      arrays[f'{name}|{qi}|ids'] = np.asarray(c.ids)
      for s in SIGNALS:
        arrays[f'{name}|{qi}|{s}'] = np.asarray(c.signals[s], dtype=np.float64)
    out['queries'][q] = r
  out['pagerank'] = eng.get_pagerank(IDS)
  out['pageview'] = eng.get_pageview(IDS)
  out['seconds'] = time.time() - t0
  return out, arrays


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('mode', choices=('dump', 'check'))
  ap.add_argument('--dir', default=str(OUT))
  ap.add_argument('--tol', type=float, default=1e-12)
  a = ap.parse_args()
  d = Path(a.dir)
  data_dir = os.environ.get('IR_DATA_DIR') or str(FP / 'data' / 'full')
  eng = Engine(data_dir)
  if a.mode == 'dump':
    cfgs = configs()
    out, arrays = collect(eng, cfgs)
    out['configs'] = cfgs
    d.mkdir(parents=True, exist_ok=True)
    (d / 'golden.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
    np.savez(d / 'golden_signals.npz', **arrays)
    print(f'dumped {len(QUERIES)} queries x {len(cfgs)} configs to {d} ({out["seconds"]:.1f} s)')
    return 0
  gold = json.loads((d / 'golden.json').read_text())
  garr = np.load(d / 'golden_signals.npz')
  out, arrays = collect(eng, gold['configs'])
  bad = []
  for q, r in gold['queries'].items():
    for k, v in r.items():
      g = out['queries'][q][k]
      if g['n'] != v['n'] or g['sha256'] != v['sha256']:
        bad.append(f'{k} {q!r}: n {v["n"]} -> {g["n"]}')
  for k in ('pagerank', 'pageview'):
    if out[k] != gold[k]:
      bad.append(f'{k}: {gold[k]} -> {out[k]}')
  max_diff, n_inexact = 0.0, 0
  for k in garr.files:
    x, y = garr[k], arrays[k]
    if k.endswith('|rows') or k.endswith('|ids'):
      if x.shape != y.shape or not np.array_equal(x, y):
        bad.append(f'candidates {k}: pool differs')
      continue
    if x.shape != y.shape:
      bad.append(f'candidates {k}: shape {x.shape} -> {y.shape}')
      continue
    if not np.array_equal(x, y):
      n_inexact += 1
      diff = float(np.max(np.abs(x - y))) if len(x) else 0.0
      max_diff = max(max_diff, diff)
      if diff > a.tol:
        bad.append(f'candidates {k}: max |diff| {diff:.3g} > {a.tol}')
  n_checks = sum(len(r) for r in gold['queries'].values()) + 2 + len(garr.files)
  print(f'checked {n_checks} outputs ({len(QUERIES)} queries x {len(gold["configs"])} configs) '
        f'in {out["seconds"]:.1f} s; signals not bit-identical: {n_inexact} '
        f'(max |diff| {max_diff:.3g})')
  if bad:
    print(f'FAIL: {len(bad)} differences')
    for b in bad[:50]:
      print('  ' + b)
    return 1
  print('OK: identical results')
  return 0


if __name__ == '__main__':
  sys.exit(main())
