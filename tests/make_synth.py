"""Write a small synthetic dataset in PLAN.md's exact data layout.

Posting indexes are written with our fixed `inverted_index_gcp.py`
(`InvertedIndex.write_a_posting_list` + `write_index`), the doc_table arrays and
pv files with np.save, so the engine reads exactly what the build agent writes.

  ../.venv/bin/python tests/make_synth.py OUT_DIR
"""
import math
import os
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

FP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FP))
import inverted_index_gcp  # noqa: E402
from inverted_index_gcp import InvertedIndex  # noqa: E402
from engine.tokenize import tokenize, tokenize_stem  # noqa: E402

# id -> (title, body). Small enough to check scores by hand (see test_engine.py).
DOCS = {
  7: ("Orchard History", "history of the orchard apple tree planting"),
  10: ("Apple Banana", "apple apple banana cherry"),
  20: ("Banana Split", "banana dessert cherry cherry"),
  30: ("Cherry Tree", "cherry tree apple orchard"),
  40: ("Durián", "durian fruit smell strong durian"),
  50: ("Apple Inc", "apple company computers phones apple apple"),
}
# (source, target, anchor text). Target 999 is not an article: dropped.
ANCHORS = [
  (10, 20, "banana split dessert"),
  (30, 10, "apple"),
  (50, 10, "apple fruit apple"),
  (20, 999, "missing page"),
  (40, 30, "cherry tree"),
  (7, 30, "cherry"),
  (10, 50, "apple computers"),
  (30, 7, "orchard history"),
]
PAGERANK = {7: 0.5, 10: 2.0, 20: 1.0, 30: 0.25, 50: 3.5}           # 40 missing -> 0
PAGEVIEWS = {7: 100, 10: 5000, 20: 20, 50: 123456789012, 1000: 77}  # 30, 40 missing


def write_index(out_dir, doc_tokens, df_min=1, block_size=None):
  """doc_tokens: {doc_id: [tokens]} -> staff-format index folder."""
  os.makedirs(out_dir, exist_ok=True)
  pl = defaultdict(list)
  for d in sorted(doc_tokens):
    for w, tf in Counter(doc_tokens[d]).items():
      pl[w].append((d, tf))
  pl = {w: p for w, p in pl.items() if len(p) >= df_min}
  old = inverted_index_gcp.BLOCK_SIZE
  if block_size:
    inverted_index_gcp.BLOCK_SIZE = block_size
  try:
    InvertedIndex.write_a_posting_list(('0', sorted(pl.items())), str(out_dir))
  finally:
    inverted_index_gcp.BLOCK_SIZE = old
  with open(os.path.join(out_dir, '0_posting_locs.pickle'), 'rb') as f:
    locs = pickle.load(f)
  idx = InvertedIndex()
  idx.df = Counter({w: len(p) for w, p in pl.items()})
  idx.posting_locs.update(locs)
  idx.write_index(str(out_dir), 'index')
  return idx


def anchor_tokens(docs, anchors, tok):
  out = defaultdict(list)
  for _, tgt, text in anchors:
    if tgt in docs:
      out[tgt].extend(tok(text))
  return out


def write_doc_table(out, ids, titles, body_len, body_norm, body_stem_len, title_len,
                    anchor_len, pagerank):
  dt = Path(out) / 'doc_table'
  dt.mkdir(parents=True, exist_ok=True)
  np.save(dt / 'doc_ids.npy', np.asarray(ids, dtype=np.int32))
  np.save(dt / 'body_len.npy', np.asarray(body_len, dtype=np.int32))
  np.save(dt / 'body_norm.npy', np.asarray(body_norm, dtype=np.float32))
  np.save(dt / 'body_stem_len.npy', np.asarray(body_stem_len, dtype=np.int32))
  np.save(dt / 'title_len.npy', np.asarray(title_len, dtype=np.int32))
  np.save(dt / 'anchor_len.npy', np.asarray(anchor_len, dtype=np.int32))
  enc = [t.encode('utf-8') for t in titles]
  with open(dt / 'titles.bin', 'wb') as f:
    f.write(b''.join(enc))
  off = np.zeros(len(enc) + 1, dtype=np.int64)
  off[1:] = np.cumsum([len(e) for e in enc])
  np.save(dt / 'title_offsets.npy', off)
  np.save(dt / 'pagerank.npy', np.asarray(pagerank, dtype=np.float32))


def write_pv(out, pageviews):
  pv = Path(out) / 'pv'
  pv.mkdir(parents=True, exist_ok=True)
  pids = sorted(pageviews)
  np.save(pv / 'pv_ids.npy', np.array(pids, dtype=np.int32))
  np.save(pv / 'pv_counts.npy', np.array([pageviews[i] for i in pids], dtype=np.int64))


def build(out_dir, docs=DOCS, anchors=ANCHORS, pagerank=PAGERANK, pageviews=PAGEVIEWS,
          body_df_min=2, block_size=30):
  """Write the full layout. body/ drops terms with df < body_df_min (like the
  A3 df > 50 filter); body_norm still covers all terms. body/ uses a tiny
  BLOCK_SIZE so posting lists span several .bin files."""
  out = Path(out_dir)
  ids = sorted(docs)
  body = {d: tokenize(docs[d][1]) for d in ids}
  body_s = {d: tokenize_stem(docs[d][1]) for d in ids}
  title = {d: tokenize(docs[d][0]) for d in ids}
  title_s = {d: tokenize_stem(docs[d][0]) for d in ids}
  anchor = anchor_tokens(docs, anchors, tokenize)
  anchor_s = anchor_tokens(docs, anchors, tokenize_stem)

  write_index(out / 'body', body, df_min=body_df_min, block_size=block_size)
  write_index(out / 'title', title)
  write_index(out / 'anchor', anchor)
  write_index(out / 'body_stem', body_s)
  write_index(out / 'title_stem', title_s)
  write_index(out / 'anchor_stem', anchor_s)

  N = len(ids)
  df = Counter(w for d in ids for w in set(body[d]))
  norms = [math.sqrt(sum((c * math.log10(N / df[w])) ** 2 for w, c in Counter(body[d]).items()))
           for d in ids]
  write_doc_table(out, ids, [docs[d][0] for d in ids],
                  [len(body[d]) for d in ids], norms, [len(body_s[d]) for d in ids],
                  [len(title[d]) for d in ids], [len(anchor.get(d, [])) for d in ids],
                  [pagerank.get(d, 0.0) for d in ids])
  write_pv(out, pageviews)
  return out


if __name__ == '__main__':
  print(build(sys.argv[1]))
