"""Check data/small/body against the full A3 index in the bucket.

1. Every term: read with the staff reader (`InvertedIndex.read_a_posting_list`)
   and with a numpy decode; both agree, length == df, doc ids increasing.
2. Some terms (including lists that span 2-4 files): the original bytes,
   fetched independently with `gcloud storage cat -r`, decode to the same list.
3. stonehenge: df 1705 and the max-tf doc is 27633 with tf 164.

Usage (from final_project/): ../.venv/bin/python tools/verify_small_index.py
"""
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

FP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FP))
sys.path.insert(0, str(FP / 'tools'))
from inverted_index_gcp import InvertedIndex, TUPLE_SIZE  # noqa: E402
from make_small_index import (decode, byte_ranges, BUCKET, PREFIX,  # noqa: E402
                              OUT)

CHECK_TERMS = ['stonehenge', 'north', 'great', 'leonardo', 'america', 'daguerre',
               'bushido', 'record']


def gcloud_bytes(locs, df):
  parts = []
  for f_name, start, end in byte_ranges(locs, df * TUPLE_SIZE):
    url = f'gs://{BUCKET}/{PREFIX}/{f_name}'
    parts.append(subprocess.run(['gcloud', 'storage', 'cat', '-r', f'{start}-{end}', url],
                                check=True, capture_output=True).stdout)
  return b''.join(parts)


def main():
  body = OUT / 'body'
  small = InvertedIndex.read_index(str(body), 'index')
  with open(OUT / 'cache' / 'full_body_index.pkl', 'rb') as f:
    full = pickle.load(f)

  n_post = 0
  for t in small.df:
    assert small.df[t] == full.df[t], t
    pl = small.read_a_posting_list(str(body), t)
    assert len(pl) == small.df[t], (t, len(pl), small.df[t])
    d, tf = np.array(pl, dtype=np.int64).T
    assert np.all(np.diff(d) > 0), t
    n_post += len(pl)
  print(f'1. {len(small.df)} terms, {n_post:,} postings: staff reader length == df, '
        'df == full df, doc ids increasing')

  for t in CHECK_TERMS:
    orig = gcloud_bytes(full.posting_locs[t], full.df[t])
    d0, tf0 = decode(orig)
    pl = small.read_a_posting_list(str(body), t)
    d1, tf1 = np.array(pl, dtype=np.int64).T
    assert np.array_equal(d0, d1) and np.array_equal(tf0, tf1), t
    print(f'2. {t:12s} df={full.df[t]:>7,} files={len(full.posting_locs[t])} '
          f'bytes={len(orig):>9,}: identical to gcloud cat -r')

  pl = small.read_a_posting_list(str(body), 'stonehenge')
  d, tf = np.array(pl).T
  i = tf.argmax()
  print(f'3. stonehenge df={small.df["stonehenge"]} max tf doc={d[i]} tf={tf[i]}')
  assert small.df['stonehenge'] == 1705 and d[i] == 27633 and tf[i] == 164
  print('all checks passed')


if __name__ == '__main__':
  main()
