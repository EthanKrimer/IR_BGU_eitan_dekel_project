"""Evaluate a search engine on the training queries and log the results.

Two modes:
  HTTP, like the staff notebook (GET <url>/<endpoint>?query=..., timeout 35 s,
  the response is a JSON list of [id, title]):
    ../.venv/bin/python eval/run_eval.py --url http://34.172.115.144:8080 \
        --version v01-bm25
    ../.venv/bin/python eval/run_eval.py --url http://127.0.0.1:8080 \
        --endpoint search_body --version v01-tfidf
  In-process, for fast tuning loops (from Python):
    from eval.run_eval import evaluate
    rows = evaluate(my_search, 'v02-bm25-k1.2', splits=('train',), log=False)
  or from the shell with --callable module:function (the function takes a
  query string and returns a list of (id, title)).

Per query: P@5, P@10, F1@30, quality (harmonic mean of P@5 and F1@30, the
staff `results_quality`) and wall time. Rows go to eval/results/versions.csv
with columns: version, timestamp, split, query, n_returned, p5, p10, f1_30,
quality, seconds.

Differences from the staff loop, on purpose:
- Predicted ids are converted to str before scoring (queries_train.json holds
  str ids). Non-str ids get a loud warning: the staff tester does NOT convert,
  so int ids would score 0 there.
- A failed request (error, timeout, non-200, bad JSON) or an empty result is
  logged with all metrics 0 and n_returned 0; the staff loop records None.
  For a timeout, seconds is the time until the failure.
- With an endpoint other than `search`, '-<endpoint>' is appended to the
  version name (unless already in it), since the CSV has no endpoint column.
"""
import argparse
import csv
import importlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

FP = Path(__file__).resolve().parents[1]
if str(FP) not in sys.path:
  sys.path.insert(0, str(FP))
from eval.metrics import precision_at_k, f1_at_k, results_quality  # noqa: E402

QUERIES = FP / 'ir_project_skeleton' / 'queries_train.json'
SPLIT = FP / 'eval' / 'split.json'
RESULTS_CSV = FP / 'eval' / 'results' / 'versions.csv'
COLUMNS = ['version', 'timestamp', 'split', 'query', 'n_returned', 'p5', 'p10',
           'f1_30', 'quality', 'seconds']
TIMEOUT = 35
SPLIT_NAMES = {'test': 'held-out', 'train': 'tuning'}


def warn(msg):
  bar = '!' * 78
  print(f'\n{bar}\n!! WARNING: {msg}\n{bar}\n', file=sys.stderr, flush=True)


def load_queries(queries_path=QUERIES, split_path=SPLIT):
  """-> list of (split, query, true_ids), in split.json order (test first)."""
  with open(queries_path) as f:
    qrels = json.load(f)
  with open(split_path) as f:
    split = json.load(f)
  out = []
  for name in ('test', 'train'):
    for q in split[name]:
      out.append((name, q, qrels[q]))
  assert len({q for _, q, _ in out}) == len(qrels), 'split does not cover queries'
  return out


def check_results(query, res, problems):
  """Validate a result list of (id, title); return ids as str."""
  if not isinstance(res, (list, tuple)):
    problems.append(f'{query!r}: result is {type(res).__name__}, not a list')
    return []
  ids = []
  for item in res:
    if not isinstance(item, (list, tuple)) or len(item) != 2:
      problems.append(f'{query!r}: item {item!r} is not an (id, title) pair')
      return []
    ids.append(item[0])
  bad = [i for i in ids if not isinstance(i, str)]
  if bad:
    problems.append(f'{query!r}: {len(bad)}/{len(ids)} ids are not str '
                    f'(e.g. {bad[0]!r} of type {type(bad[0]).__name__}); '
                    'the staff tester compares as-is and would score them 0')
  ids = [str(i) for i in ids]
  if len(set(ids)) != len(ids):
    problems.append(f'{query!r}: duplicate ids in the result list')
  return ids


def score(true_ids, pred_ids):
  return dict(p5=precision_at_k(true_ids, pred_ids, 5),
              p10=precision_at_k(true_ids, pred_ids, 10),
              f1_30=f1_at_k(true_ids, pred_ids, 30),
              quality=results_quality(true_ids, pred_ids))


def http_engine(url, endpoint='search', timeout=TIMEOUT):
  """A callable doing the staff HTTP request. Returns (results, seconds).

  Time is measured like the staff loop: from before the request until the
  response arrives (before JSON parsing).
  """
  import requests
  url = url.rstrip('/') + '/' + endpoint

  def call(query):
    t0 = time.time()
    try:
      res = requests.get(url, {'query': query}, timeout=timeout)
    except Exception as e:  # timeout, connection error
      return e, time.time() - t0
    dt = time.time() - t0
    if res.status_code != 200:
      return RuntimeError(f'HTTP {res.status_code}'), dt
    try:
      return res.json(), dt
    except ValueError as e:
      return e, dt
  return call


def _timed(fn):
  def call(query):
    t0 = time.time()
    try:
      res = fn(query)
    except Exception as e:
      return e, time.time() - t0
    return res, time.time() - t0
  return call


def evaluate(fn, version, splits=('test', 'train'), log=True, replace=False,
             csv_path=RESULTS_CSV, queries=None, max_results=100, quiet=False,
             _timed_fn=None):
  """Run every query of `splits` through fn(query) -> [(id, title), ...].

  Returns the list of row dicts. With log=True appends them to csv_path;
  if the version is already in the file it raises unless replace=True, which
  first drops that version's old rows. `max_results` only triggers a warning
  (use None for search_title / search_anchor, which return all matches).
  """
  queries = load_queries() if queries is None else queries
  call = _timed_fn if _timed_fn is not None else _timed(fn)
  csv_path = Path(csv_path)
  if log:
    _check_version(csv_path, version, replace)

  rows, problems, errors = [], [], []
  for split, q, true_ids in queries:
    if split not in splits:
      continue
    res, dt = call(q)
    if isinstance(res, Exception):
      errors.append(f'{q!r}: {type(res).__name__}: {res}')
      pred = []
    else:
      pred = check_results(q, res, problems)
      if not pred:
        problems.append(f'{q!r}: empty result (the staff loop would crash on it '
                        'and record None)')
      if max_results is not None and len(pred) > max_results:
        problems.append(f'{q!r}: {len(pred)} results, more than {max_results}')
    row = dict(version=version, timestamp=datetime.now().isoformat(timespec='seconds'),
               split=split, query=q, n_returned=len(pred), **score(true_ids, pred),
               seconds=round(dt, 4))
    rows.append(row)
    if not quiet:
      print(f"  [{split:5s}] q={row['quality']:.3f} p10={row['p10']:.2f} "
            f"n={row['n_returned']:3d} {dt:6.2f}s  {q}", flush=True)

  for e in errors:
    warn(f'request failed: {e}')
  if problems:
    warn(f'{len(problems)} problem(s) with returned results:\n!!   ' +
         '\n!!   '.join(problems[:20]) + ('\n!!   ...' if len(problems) > 20 else ''))
  if log and rows:
    _append(csv_path, rows, version if replace else None)
  summarize(rows, version)
  return rows


def _check_version(csv_path, version, replace):
  if not csv_path.exists() or replace:
    return
  with open(csv_path, newline='') as f:
    if any(r['version'] == version for r in csv.DictReader(f)):
      raise ValueError(f'version {version!r} already in {csv_path}; '
                       'pick a new name or pass replace=True / --replace')


def _append(csv_path, rows, drop_version=None):
  csv_path.parent.mkdir(parents=True, exist_ok=True)
  old = []
  if csv_path.exists():
    with open(csv_path, newline='') as f:
      reader = csv.DictReader(f)
      if reader.fieldnames != COLUMNS:
        raise ValueError(f'{csv_path} has columns {reader.fieldnames}, '
                         f'expected {COLUMNS}')
      old = list(reader)
  if drop_version is not None:
    old = [r for r in old if r['version'] != drop_version]
  with open(csv_path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=COLUMNS)
    w.writeheader()
    w.writerows(old)
    w.writerows(rows)


def summarize(rows, version=''):
  """Print per-split means; returns {split: stats dict}."""
  out = {}
  print(f'\n== {version}')
  print(f"{'split':18s} {'n':>3s} {'quality':>8s} {'P@5':>6s} {'P@10':>6s} "
        f"{'F1@30':>6s} {'mean s':>7s} {'max s':>7s}")
  for split in ('test', 'train'):
    rs = [r for r in rows if r['split'] == split]
    if not rs:
      continue
    mean = lambda k: sum(r[k] for r in rs) / len(rs)  # noqa: E731
    s = dict(n=len(rs), quality=mean('quality'), p5=mean('p5'), p10=mean('p10'),
             f1_30=mean('f1_30'), mean_s=mean('seconds'),
             max_s=max(r['seconds'] for r in rs),
             over_35=[r['query'] for r in rs if r['seconds'] >= TIMEOUT])
    out[split] = s
    label = f'{split} ({SPLIT_NAMES[split]})'
    print(f"{label:18s} {s['n']:3d} {s['quality']:8.3f} {s['p5']:6.3f} "
          f"{s['p10']:6.3f} {s['f1_30']:6.3f} {s['mean_s']:7.3f} {s['max_s']:7.3f}")
  for split, s in out.items():
    for q in s['over_35']:
      warn(f'[{split}] query over {TIMEOUT} s: {q!r}')
    if s['p10'] <= 0.1:
      warn(f'[{split}] mean P@10 = {s["p10"]:.3f} is not above 0.1 (pass minimum)')
    if s['mean_s'] >= 1.0:
      print(f'note: [{split}] mean time {s["mean_s"]:.2f} s is not under the 1 s target')
  return out


def main(argv=None):
  ap = argparse.ArgumentParser(description='Evaluate an engine on the training queries.')
  ap.add_argument('--version', required=True, help='e.g. v03-bm25-k1.2-b0.75')
  src = ap.add_mutually_exclusive_group(required=True)
  src.add_argument('--url', help='engine base URL, e.g. http://127.0.0.1:8080')
  src.add_argument('--callable', help='module:function, run in-process')
  ap.add_argument('--endpoint', default='search',
                  choices=['search', 'search_body', 'search_title', 'search_anchor'])
  ap.add_argument('--split', default='all', choices=['all', 'test', 'train'])
  ap.add_argument('--no-log', action='store_true', help='do not write the CSV')
  ap.add_argument('--replace', action='store_true',
                  help='replace existing rows of this version')
  ap.add_argument('--csv', type=Path, default=RESULTS_CSV)
  args = ap.parse_args(argv)

  version = args.version
  if args.endpoint != 'search' and args.endpoint not in version:
    version = f'{version}-{args.endpoint}'
  splits = ('test', 'train') if args.split == 'all' else (args.split,)
  max_results = 100 if args.endpoint in ('search', 'search_body') else None
  if args.url:
    timed = http_engine(args.url, args.endpoint)
    fn = None
  else:
    mod, func = args.callable.split(':')
    fn, timed = getattr(importlib.import_module(mod), func), None
  evaluate(fn, version, splits=splits, log=not args.no_log, replace=args.replace,
           csv_path=args.csv, max_results=max_results, _timed_fn=timed)


if __name__ == '__main__':
  main()
