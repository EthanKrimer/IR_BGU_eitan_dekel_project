"""Build a small body index holding only the training-query terms.

Reads the full A3 body index (`gs://ir-course-6503-data/postings_gcp/`) with
byte-range reads, so only the posting lists we need are downloaded, and writes
them in the same staff format to `data/small/body/` with our fixed
`InvertedIndex.write_a_posting_list`. df comes from the full index unchanged.

Usage (from final_project/):
  ../.venv/bin/python tools/make_small_index.py
  ../.venv/bin/python tools/make_small_index.py --extra-terms foo bar

Outputs:
  data/small/body/index.pkl, 0_*.bin, 0_posting_locs.pickle
  data/small/meta.json        N, source, terms, bytes fetched, missing terms
  data/small/term_sizes.csv   df and posting-list bytes per term
  data/small/query_sizes.csv  total postings per training query
Reads only from GCS; creates no GCP resources and writes nothing to buckets.
"""
import argparse
import csv
import json
import os
import pickle
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

FP = Path(__file__).resolve().parents[1]          # final_project/
sys.path.insert(0, str(FP))
import inverted_index_gcp                          # noqa: E402  (our fixed copy)
from inverted_index_gcp import InvertedIndex, BLOCK_SIZE, TUPLE_SIZE  # noqa: E402
from engine.tokenize import tokenize               # noqa: E402

PROJECT_ID = 'ir-course-6503'
BUCKET = 'ir-course-6503-data'
PREFIX = 'postings_gcp'
N_DOCS = 6348910
QUERIES = FP / 'ir_project_skeleton' / 'queries_train.json'
OUT = FP / 'data' / 'small'


def decode(b):
  """6-byte big-endian (doc_id:4, tf:2) entries -> (doc_ids, tfs) int arrays."""
  a = np.frombuffer(b, dtype=np.uint8).reshape(-1, TUPLE_SIZE)
  doc_ids = a[:, :4].copy().view('>u4').ravel().astype(np.int64)
  tfs = a[:, 4:].copy().view('>u2').ravel().astype(np.int64)
  return doc_ids, tfs


def byte_ranges(locs, n_bytes):
  """The (file, start, end_inclusive) reads MultiFileReader.read would do."""
  out = []
  for f_name, offset in locs:
    if n_bytes <= 0:
      break
    n_read = min(n_bytes, BLOCK_SIZE - offset)
    out.append((f_name, offset, offset + n_read - 1))
    n_bytes -= n_read
  if n_bytes != 0:
    raise ValueError(f'locations too short: {n_bytes} bytes left')
  return out


def get_bucket():
  from google.cloud import storage
  return storage.Client(PROJECT_ID).bucket(BUCKET)


def fetch_list(bucket, prefix, locs, df):
  parts = []
  for f_name, start, end in byte_ranges(locs, df * TUPLE_SIZE):
    b = bucket.blob(f'{prefix}/{f_name}').download_as_bytes(start=start, end=end)
    if len(b) != end - start + 1:
      raise IOError(f'{f_name}: asked {end - start + 1} bytes, got {len(b)}')
    parts.append(b)
  return b''.join(parts)


def load_full_index(cache):
  if not cache.exists():
    cache.parent.mkdir(parents=True, exist_ok=True)
    print(f'downloading {PREFIX}/index.pkl -> {cache}')
    get_bucket().blob(f'{PREFIX}/index.pkl').download_to_filename(str(cache))
  with open(cache, 'rb') as f:
    return pickle.load(f)


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--queries', type=Path, default=QUERIES)
  ap.add_argument('--out', type=Path, default=OUT)
  ap.add_argument('--extra-terms', nargs='*', default=[],
                  help='raw words to add (tokenized like queries)')
  ap.add_argument('--max-mb', type=float, default=500,
                  help='refuse to fetch more than this many MB')
  ap.add_argument('--workers', type=int, default=16)
  args = ap.parse_args()

  with open(args.queries) as f:
    queries = list(json.load(f))
  q_terms = {q: tokenize(q) for q in queries}
  extra = tokenize(' '.join(args.extra_terms))
  terms = sorted({t for ts in q_terms.values() for t in ts} | set(extra))

  full = load_full_index(args.out / 'cache' / 'full_body_index.pkl')
  missing = [t for t in terms if t not in full.df]
  present = [t for t in terms if t in full.df]
  # Words in the queries the staff tokenizer drops (stopwords, < 3 chars).
  dropped = sorted({w for q in queries for w in q.lower().split()} -
                   {t for ts in q_terms.values() for t in ts})
  total = sum(full.df[t] * TUPLE_SIZE for t in present)
  print(f'{len(terms)} terms, {len(present)} in full index, missing: {missing}')
  print(f'query words dropped by tokenize: {dropped}')
  print(f'to fetch: {total:,} bytes ({total / 2**20:.1f} MiB)')
  if total > args.max_mb * 2**20:
    sys.exit(f'refusing: more than --max-mb {args.max_mb}')

  bucket = get_bucket()
  t0 = time.time()
  with ThreadPoolExecutor(args.workers) as ex:
    blobs = dict(zip(present, ex.map(
      lambda t: fetch_list(bucket, PREFIX, full.posting_locs[t], full.df[t]),
      present)))
  fetched = sum(len(b) for b in blobs.values())
  print(f'fetched {fetched:,} bytes in {time.time() - t0:.1f} s')

  # Sanity: each list has df entries, sorted, unique doc ids, tf >= 1.
  for t in present:
    d, tf = decode(blobs[t])
    assert len(d) == full.df[t], t
    assert np.all(np.diff(d) > 0), f'{t}: doc ids not strictly increasing'
    assert tf.min() >= 1, f'{t}: tf 0'

  body = args.out / 'body'
  if body.exists():
    shutil.rmtree(body)
  body.mkdir(parents=True)

  def lists():
    for t in present:
      d, tf = decode(blobs[t])
      yield t, list(zip(d.tolist(), tf.tolist()))

  InvertedIndex.write_a_posting_list(('0', lists()), str(body))
  with open(body / '0_posting_locs.pickle', 'rb') as f:
    locs = pickle.load(f)
  small = InvertedIndex()
  small.df = Counter({t: full.df[t] for t in present})
  small.posting_locs.update(locs)
  small.write_index(str(body), 'index')

  # Per-term and per-query size tables.
  rows = sorted(((t, full.df[t], full.df[t] * TUPLE_SIZE) for t in present),
                key=lambda r: -r[2])
  with open(args.out / 'term_sizes.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['term', 'df', 'bytes'])
    w.writerows(rows)
  qrows = []
  for q, ts in q_terms.items():
    u = sorted(set(ts) & set(present))
    n = sum(full.df[t] for t in u)
    big = max(u, key=lambda t: full.df[t]) if u else ''
    qrows.append((q, len(u), n, n * TUPLE_SIZE, big))
  qrows.sort(key=lambda r: -r[2])
  with open(args.out / 'query_sizes.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['query', 'n_terms', 'postings', 'bytes', 'largest_term'])
    w.writerows(qrows)

  meta = {
    'N': N_DOCS,
    'source': f'gs://{BUCKET}/{PREFIX}/',
    'tokenizer': 'engine.tokenize.tokenize',
    'n_terms': len(present),
    'terms': present,
    'missing_terms': missing,
    'query_words_dropped_by_tokenize': dropped,
    'bytes_fetched': fetched,
    'created': time.strftime('%Y-%m-%dT%H:%M:%S'),
  }
  with open(args.out / 'meta.json', 'w') as f:
    json.dump(meta, f, indent=1)
  print(f'wrote {body} ({len(present)} terms) and meta.json')


if __name__ == '__main__':
  main()
