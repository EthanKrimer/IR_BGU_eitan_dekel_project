"""Engine benchmarks (not a pytest file).

  ../.venv/bin/python tests/bench.py synthetic --out DIR   # 100k / 1M / 3M lists, 6.35M docs
  ../.venv/bin/python tests/bench.py real --out DIR        # real A3 lists from data/small/body
  ../.venv/bin/python tests/bench.py dict                  # term dictionary RAM / load time
  IR_DATA_DIR=... ../.venv/bin/python tests/bench.py full [--threads 0 1 2]
      # the 30 training queries on real data: the four query endpoints
      # (mean / max of the best of --reps), plus search's per-field seconds

`synthetic` and `real` build a 6,348,910-row doc table with random ids, lengths
and norms of realistic magnitude (the real one does not exist yet). `real`
uses data/small/body (the A3 lists of the training-query terms) as body/ and
body_stem/, plus synthetic title/ and anchor/ lists for the same terms sized
TITLE_FRAC / ANCHOR_FRAC of the body df (a guess; the real sizes come with B3).
Times are per query, warm page cache unless noted.
"""
import argparse
import gc
import json
import os
import pickle
import resource
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

FP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FP))
sys.path.insert(0, str(FP / 'tests'))
from engine.core import Engine  # noqa: E402
from engine.postings import PostingIndex, load_index_pickle, _compact_from_pickle  # noqa: E402
from engine.tokenize import tokenize  # noqa: E402

N = 6348910
MAX_ID = 70_000_000
TITLE_FRAC, ANCHOR_FRAC = 0.02, 0.3


def rss_mb():
  r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
  return r / 2**20 if sys.platform == 'darwin' else r / 1024


def make_doc_ids(rng, must_have=None):
  ids = rng.choice(MAX_ID, int(N * 1.05), replace=False)
  if must_have is not None:
    ids = np.concatenate([must_have, ids])
  ids = np.unique(ids)
  if must_have is not None:
    keep = np.isin(ids, must_have)
    extra = np.flatnonzero(~keep)
    drop = rng.choice(extra, len(ids) - N, replace=False)
    keep[:] = True
    keep[drop] = False
    ids = ids[keep]
  else:
    ids = np.sort(rng.choice(ids, N, replace=False))
  assert len(ids) == N
  return ids


def write_doc_table(out, ids, rng):
  dt = Path(out) / 'doc_table'
  dt.mkdir(parents=True, exist_ok=True)
  np.save(dt / 'doc_ids.npy', ids.astype(np.int32))
  blen = np.maximum(1, rng.lognormal(5.5, 1.1, N)).astype(np.int32)   # median ~250 tokens
  np.save(dt / 'body_len.npy', blen)
  np.save(dt / 'body_stem_len.npy', blen)
  np.save(dt / 'body_norm.npy', (np.sqrt(blen) * rng.uniform(1.5, 3.0, N)).astype(np.float32))
  np.save(dt / 'title_len.npy', rng.integers(1, 8, N).astype(np.int32))
  np.save(dt / 'anchor_len.npy', rng.poisson(20, N).astype(np.int32))
  titles = [f'Article {i}'.encode() for i in ids.tolist()]
  with open(dt / 'titles.bin', 'wb') as f:
    f.write(b''.join(titles))
  off = np.zeros(N + 1, np.int64)
  off[1:] = np.cumsum([len(t) for t in titles])
  np.save(dt / 'title_offsets.npy', off)
  np.save(dt / 'pagerank.npy', rng.pareto(1.5, N).astype(np.float32))
  pv = Path(out) / 'pv'
  pv.mkdir(exist_ok=True)
  np.save(pv / 'pv_ids.npy', ids.astype(np.int32))
  np.save(pv / 'pv_counts.npy', rng.pareto(1.2, N).astype(np.int64) * 10)


def write_fast_index(out_dir, lists):
  """lists: {term: (ids sorted, tf)} -> staff layout, bytes made with numpy and
  written through the staff MultiFileWriter (same files and locations as
  write_a_posting_list, without its per-tuple Python loop)."""
  from inverted_index_gcp import InvertedIndex, MultiFileWriter
  os.makedirs(out_dir, exist_ok=True)
  idx = InvertedIndex()
  w = MultiFileWriter(str(out_dir), '0')
  for t, (ids, tf) in lists.items():
    a = np.empty(len(ids), dtype=[('id', '>u4'), ('tf', '>u2')])
    a['id'], a['tf'] = ids, np.minimum(tf, 65535)
    idx.posting_locs[t].extend(w.write(a.tobytes()))
    idx.df[t] = len(ids)
  w.close()
  idx.write_index(str(out_dir), 'index')


def time_query(fn, reps):
  ts = []
  for _ in range(reps):
    t = time.perf_counter()
    fn()
    ts.append(time.perf_counter() - t)
  return ts[0], float(np.median(ts[1:])) if reps > 1 else ts[0]


def bench_synthetic(out, reps):
  rng = np.random.default_rng(0)
  out = Path(out)
  if not (out / 'doc_table' / 'doc_ids.npy').exists():
    ids = make_doc_ids(rng)
    write_doc_table(out, ids, rng)
    lists = {}
    for name, n in (('t100k', 100_000), ('t1m', 1_000_000), ('t3m', 3_000_000),
                    ('u100k', 100_000), ('u1m', 1_000_000)):
      sel = np.sort(rng.choice(N, n, replace=False))
      lists[name] = (ids[sel], rng.geometric(0.3, n))
    for f in ('body', 'title', 'anchor'):
      write_fast_index(out / f, lists if f == 'body' else
                       {k: (v[0][::50], v[1][::50]) for k, v in lists.items()})
  t = time.perf_counter()
  eng = Engine(str(out))
  print(f'load {time.perf_counter() - t:.1f} s, peak RSS {rss_mb():.0f} MB')
  body = eng.indexes['body']
  print('\nper list: read+decode | rows (searchsorted) | BM25 accumulate (ms, warm)')
  for t in ('t100k', 't1m', 't3m'):
    def dec():
      return body.postings(t)
    _, d = time_query(dec, reps)
    ids_, tf = dec()
    _, r = time_query(lambda: eng.dt.rows(ids_), reps)
    _, s = time_query(lambda: eng.bm25_acc('body', {t: 1}, 1.2, 0.75), reps)
    print(f'  {t:6s} {d*1e3:7.1f} | {r*1e3:7.1f} | total bm25 {s*1e3:7.1f}')
  print('\nqueries (ms, cold-first / warm median): search_body | search (body bm25 + title + anchor)')
  for q in ('t100k', 't1m', 't3m', 't100k t1m', 't1m u1m', 't3m t1m u1m', 't3m t1m u1m t100k u100k'):
    c1, w1 = time_query(lambda: eng.search_body(q), reps)
    c2, w2 = time_query(lambda: eng.search(q, {'stem': False}), reps)
    n = sum(body.df(x) for x in q.split())
    print(f'  {q:28s} {n/1e6:5.2f}M postings  {c1*1e3:7.0f}/{w1*1e3:5.0f} | {c2*1e3:7.0f}/{w2*1e3:5.0f}')
  print(f'peak RSS {rss_mb():.0f} MB')


def bench_real(out, reps):
  small = FP / 'data' / 'small'
  meta = json.load(open(small / 'meta.json'))
  rng = np.random.default_rng(0)
  out = Path(out)
  if not (out / 'doc_table' / 'doc_ids.npy').exists():
    src = PostingIndex(str(small / 'body'))
    all_ids = np.unique(np.concatenate([src.postings(t)[0] for t in meta['terms']]))
    ids = make_doc_ids(rng, all_ids)
    write_doc_table(out, ids, rng)
    for f in ('body', 'body_stem'):
      if not (out / f).exists():
        os.symlink(small / 'body', out / f)
    for f, frac in (('title', TITLE_FRAC), ('anchor', ANCHOR_FRAC)):
      lists = {}
      for t in meta['terms']:
        n = max(1, int(src.df(t) * frac))
        sel = np.sort(rng.choice(N, n, replace=False))
        lists[t] = (ids[sel], rng.geometric(0.5, n))
      write_fast_index(out / f, lists)
      if not (out / (f + '_stem')).exists():
        os.symlink(out / f, out / (f + '_stem'))
  t = time.perf_counter()
  eng = Engine(str(out))
  print(f'load {time.perf_counter() - t:.1f} s, peak RSS {rss_mb():.0f} MB')
  qs = json.load(open(FP / 'ir_project_skeleton' / 'queries_train.json'))
  body = eng.indexes['body']
  rows = []
  for q in qs:
    toks = tokenize(q)
    n = sum(body.df(t) for t in set(toks))
    _, dec = time_query(lambda: [body.postings(t) for t in set(toks)], reps)
    _, sb = time_query(lambda: eng.search_body(q), reps)
    _, bm = time_query(lambda: eng.bm25_acc('body', Counter(toks), 1.2, 0.75), reps)
    c, s = time_query(lambda: eng.search(q, {'stem': False}), reps)
    rows.append((q, n, dec, bm, sb, s, c))
  rows.sort(key=lambda r: -r[1])
  print('\nquery | body postings | read+decode | body BM25 | search_body | search (warm; first) [ms]')
  for q, n, dec, bm, sb, s, c in rows:
    print(f'{q:40s} {n:9,d} {dec*1e3:7.1f} {bm*1e3:7.1f} {sb*1e3:7.1f} {s*1e3:7.1f} ({c*1e3:5.0f})')
  a = np.array([r[2:] for r in rows])
  print(f'{"MEAN":40s} {np.mean([r[1] for r in rows]):9,.0f} ' +
        ' '.join(f'{v*1e3:7.1f}' for v in a.mean(0)[:4]) + f' ({a[:, 4].mean()*1e3:5.0f})')
  print(f'{"MAX":40s} {max(r[1] for r in rows):9,d} ' + ' '.join(f'{v*1e3:7.1f}' for v in a.max(0)[:4]))
  print(f'peak RSS {rss_mb():.0f} MB')


def bench_dict():
  pkl = FP / 'data' / 'small' / 'cache' / 'full_body_index.pkl'
  if not pkl.exists():
    sys.exit(f'{pkl} missing (written by tools/make_small_index.py)')
  print(f'{pkl.name}: {pkl.stat().st_size / 2**20:.1f} MiB on disk')
  r0 = rss_mb()
  t = time.perf_counter()
  idx = load_index_pickle(pkl)
  t_un = time.perf_counter() - t
  r1 = rss_mb()
  n = len(idx.posting_locs)
  nloc = sum(len(v) for v in idx.posting_locs.values())
  print(f'unpickled staff object: {n:,} terms, {nloc:,} locations, {t_un:.1f} s, '
        f'peak RSS +{r1 - r0:.0f} MB ({(r1 - r0) * 2**20 / n:.0f} B/term)')
  del idx
  gc.collect()
  tmp = Path('/tmp') if not os.environ.get('TMPDIR') else Path(os.environ['TMPDIR'])
  d = tmp / 'bench_dict_idx'
  shutil.rmtree(d, ignore_errors=True)
  d.mkdir()
  os.symlink(pkl, d / 'index.pkl')
  t = time.perf_counter()
  PostingIndex(str(d), str(d / 'cache'))
  t_conv = time.perf_counter() - t
  t = time.perf_counter()
  ix = PostingIndex(str(d), str(d / 'cache'))
  t_load = time.perf_counter() - t
  print(f'compact dictionary: {ix.nbytes() / 2**20:.1f} MiB ({ix.nbytes() / n:.0f} B/term); '
        f'first load (unpickle + convert + save) {t_conv:.1f} s, cached load {t_load:.2f} s')
  terms = ['north', 'america', 'viking', 'zzzz', 'history']
  t = time.perf_counter()
  for _ in range(10000):
    for w in terms:
      ix.df(w)
  print(f'term lookup: {(time.perf_counter() - t) / 50000 * 1e6:.1f} us')
  shutil.rmtree(d)


def bench_full(threads_list, reps):
  from engine import default_data_dir
  from engine.config import merged
  qs = list(json.loads((FP / 'ir_project_skeleton' / 'queries_train.json').read_text()))
  t = time.perf_counter()
  eng = Engine(default_data_dir())
  print(f'load {time.perf_counter() - t:.1f} s, peak RSS {rss_mb():.0f} MB')
  for threads in threads_list:
    if threads is not None:
      eng = Engine(eng.data_dir, threads=threads)
    print(f'\nthreads={eng.threads}')
    for q in qs:  # warm the page cache
      eng.search(q)
    for name in ('search', 'search_body', 'search_title', 'search_anchor'):
      fn = getattr(eng, name)
      ts = []
      for q in qs:
        ts.append(min(time_query(lambda: fn(q), 1)[0] for _ in range(reps)))
      print(f'  {name:14s} mean {np.mean(ts) * 1e3:7.1f} ms   max {np.max(ts) * 1e3:7.1f} ms')
    cfg = merged()
    sec = defaultdict(float)
    for q in qs:
      for k, v in eng.candidates(q, cfg).info['seconds'].items():
        sec[k] += v / len(qs)
    print('  candidates seconds (mean ms): ' +
          ', '.join(f'{k} {v * 1e3:.1f}' for k, v in sec.items()))


if __name__ == '__main__':
  ap = argparse.ArgumentParser()
  ap.add_argument('mode', choices=['synthetic', 'real', 'dict', 'full'])
  ap.add_argument('--out', help='work dir for the generated data')
  ap.add_argument('--reps', type=int, default=4)
  ap.add_argument('--threads', type=int, nargs='*', help='full: thread counts to compare '
                  '(default: $IR_THREADS or 2)')
  a = ap.parse_args()
  if a.mode == 'dict':
    bench_dict()
  elif a.mode == 'full':
    bench_full(a.threads or [None], a.reps)
  else:
    if not a.out:
      ap.error('--out is required')
    (bench_synthetic if a.mode == 'synthetic' else bench_real)(a.out, a.reps)
