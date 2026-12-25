"""Engine against the real build outputs, when they exist (skipped otherwise).

data/sample/  the build agent's 2,000-article sample in PLAN.md's layout. Its
              input parquet (data/sample/_build/input/) gives an independent
              brute-force reference for every table and for the rankers.
data/small/   the A3 body posting lists of the training-query terms.

Anchor semantics checked here (build_lib._page_links): links to articles in
the corpus only, self-links dropped, a (target, text) repeated on one source
page counted once.
"""
import glob
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

from engine.core import Engine
from engine.postings import PostingIndex
from engine.tokenize import tokenize, tokenize_stem

FP = Path(__file__).resolve().parents[1]
SAMPLE = FP / 'data' / 'sample'
SMALL = FP / 'data' / 'small'
QUERIES = list(json.load(open(FP / 'ir_project_skeleton' / 'queries_train.json')))

need_sample = pytest.mark.skipif(not (SAMPLE / 'doc_table' / 'doc_ids.npy').exists(),
                                 reason='data/sample not built yet')
need_small = pytest.mark.skipif(not (SMALL / 'body' / 'index.pkl').exists(),
                                reason='data/small not built yet')


@pytest.fixture(scope='module')
def seng(tmp_path_factory):
  # Term caches go to a temp dir so the shared data folder is not written.
  import os
  os.environ['IR_CACHE_DIR'] = str(tmp_path_factory.mktemp('cache'))
  try:
    return Engine(str(SAMPLE))
  finally:
    del os.environ['IR_CACHE_DIR']


@pytest.fixture(scope='module')
def raw():
  import pandas as pd
  files = sorted(glob.glob(str(SAMPLE / '_build' / 'input' / '*.parquet')))
  if not files:
    pytest.skip('sample input parquet not found')
  df = pd.concat([pd.read_parquet(f) for f in files])
  return {int(r.id): (r.title, r.text, list(r.anchor_text) if r.anchor_text is not None else [])
          for r in df.itertuples()}


def _anchor_tokens(raw, tok):
  out = defaultdict(Counter)
  for src, (_, _, links) in raw.items():
    seen = set()
    for l in links:
      tgt, text = l['id'], l['text']
      if tgt is None or tgt == src or not text:
        continue
      seen.add((int(tgt), text))
    for tgt, text in seen:
      if tgt in raw:
        out[tgt].update(tok(text))
  return out


def _postings_ref(doc_counters, df_min=1):
  pl = defaultdict(list)
  for d in sorted(doc_counters):
    for w, c in doc_counters[d].items():
      pl[w].append((d, min(c, 65535)))
  return {w: p for w, p in pl.items() if len(p) >= df_min}


@need_sample
def test_sample_loads(seng):
  assert seng.N == len(seng.dt.doc_ids) > 0
  assert set(seng.indexes) >= {'title', 'anchor', 'body_stem', 'title_stem', 'anchor_stem'}


@need_sample
@pytest.mark.parametrize('name', ['body', 'title', 'anchor', 'body_stem', 'title_stem', 'anchor_stem'])
def test_sample_index_wellformed(seng, name):
  if name not in seng.indexes:
    pytest.skip(f'{name}/ not in sample')
  ix = seng.indexes[name]
  from inverted_index_gcp import InvertedIndex
  staff = InvertedIndex.read_index(str(SAMPLE / name), 'index')
  assert ix.n_terms == len(staff.posting_locs)
  terms = sorted(staff.posting_locs)
  random.Random(0).shuffle(terms)
  doc_ids = set(seng.dt.doc_ids.tolist())
  for w in terms[:300]:
    d, tf = ix.postings(w)
    assert len(d) == staff.df[w]
    assert (np.diff(d) > 0).all() and (tf >= 1).all()
    assert set(d.tolist()) <= doc_ids, f'{name}/{w}: ids outside doc_ids'
    assert list(zip(d.tolist(), tf.astype(int).tolist())) == \
        staff.read_a_posting_list(str(SAMPLE / name), w)


@need_sample
def test_sample_doc_table_matches_raw(seng, raw):
  dt = seng.dt
  ids = sorted(raw)
  assert dt.doc_ids.tolist() == ids
  assert dt.titles(np.arange(dt.N)) == [raw[i][0] for i in ids]
  assert dt.title_len.tolist() == [len(tokenize(raw[i][0])) for i in ids]
  assert dt.body_len.tolist() == [len(tokenize(raw[i][1])) for i in ids]
  assert dt.body_stem_len.tolist() == [len(tokenize_stem(raw[i][1])) for i in ids]
  anc = _anchor_tokens(raw, tokenize)
  assert dt.anchor_len.tolist() == [sum(anc[i].values()) for i in ids]
  N = len(ids)
  body = {i: Counter(tokenize(raw[i][1])) for i in ids}
  df = Counter(w for c in body.values() for w in c)
  norm = [math.sqrt(sum((c * math.log10(N / df[w])) ** 2 for w, c in body[i].items())) for i in ids]
  np.testing.assert_allclose(dt.body_norm, norm, rtol=1e-5)


@need_sample
@pytest.mark.parametrize('name,df_min', [('title', 1), ('title_stem', 1), ('anchor', 1),
                                         ('anchor_stem', 1), ('body_stem', 3)])
def test_sample_postings_match_raw(seng, raw, name, df_min):
  tok = tokenize_stem if name.endswith('_stem') else tokenize
  if name.startswith('title'):
    docs = {i: Counter(tok(raw[i][0])) for i in raw}
  elif name.startswith('anchor'):
    docs = _anchor_tokens(raw, tok)
  else:
    docs = {i: Counter(tok(raw[i][1])) for i in raw}
  ref = _postings_ref(docs, df_min)
  ix = seng.indexes[name]
  assert ix.n_terms == len(ref)
  for w, p in ref.items():
    d, tf = ix.postings(w)
    assert list(zip(d.tolist(), tf.astype(int).tolist())) == p, (name, w)


@need_sample
def test_sample_search_title_brute_force(seng, raw):
  titles = {i: set(tokenize(raw[i][0])) for i in raw}
  vocab = sorted({w for t in titles.values() for w in t})
  rnd = random.Random(1)
  queries = QUERIES + [' '.join(rnd.sample(vocab, 3)) for _ in range(30)]
  for q in queries:
    qt = set(tokenize(q))
    exp = sorted(((i, len(qt & t)) for i, t in titles.items() if qt & t), key=lambda x: (-x[1], x[0]))
    assert [r[0] for r in seng.search_title(q)] == [str(i) for i, _ in exp], q


@need_sample
def test_sample_search_anchor_brute_force(seng, raw):
  anc = {i: set(c) for i, c in _anchor_tokens(raw, tokenize).items()}
  vocab = sorted({w for t in anc.values() for w in t})
  rnd = random.Random(2)
  for q in QUERIES + [' '.join(rnd.sample(vocab, 3)) for _ in range(30)]:
    qt = set(tokenize(q))
    exp = sorted(((i, len(qt & t)) for i, t in anc.items() if qt & t), key=lambda x: (-x[1], x[0]))
    assert [r[0] for r in seng.search_anchor(q)] == [str(i) for i, _ in exp], q


@need_sample
def test_sample_bm25_body_stem_brute_force(seng, raw):
  N = len(raw)
  body = {i: Counter(tokenize_stem(raw[i][1])) for i in raw}
  df = Counter(w for c in body.values() for w in c)
  lens = {i: sum(c.values()) for i, c in body.items()}
  avgdl = sum(lens.values()) / N
  k1, b = 1.2, 0.75
  for q in QUERIES[:10]:
    qt = Counter(w for w in tokenize_stem(q) if df[w] >= 3)
    ref = Counter()
    for i, c in body.items():
      for w, qw in qt.items():
        if w in c:
          idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
          ref[i] += qw * idf * c[w] * (k1 + 1) / (c[w] + k1 * (1 - b + b * lens[i] / avgdl))
    acc = seng.bm25_acc('body_stem', Counter(tokenize_stem(q)), k1, b)
    got = {int(seng.dt.doc_ids[r]): acc[r] for r in np.flatnonzero(acc)}
    assert got == pytest.approx(dict(ref), rel=1e-9), q


@need_sample
def test_sample_all_methods_on_training_queries(seng):
  for q in QUERIES:
    res = seng.search(q)
    assert 0 < len(res) <= 100
    assert all(isinstance(i, str) and isinstance(t, str) for i, t in res)
    assert len(seng.search_body(q)) <= 100
  some = seng.dt.doc_ids[:5].tolist()
  assert len(seng.get_pagerank(some)) == 5 and len(seng.get_pageview(some)) == 5


@need_small
def test_small_body_index():
  meta = json.load(open(SMALL / 'meta.json'))
  ix = PostingIndex(str(SMALL / 'body'))
  assert ix.n_terms == meta['n_terms']
  from inverted_index_gcp import InvertedIndex
  staff = InvertedIndex.read_index(str(SMALL / 'body'), 'index')
  for t in meta['terms']:
    d, tf = ix.postings(t)
    assert len(d) == staff.df[t] == ix.df(t)
    assert (np.diff(d) > 0).all() and (tf >= 1).all()
  # Full staff decode only for the small lists (the staff loop is slow).
  for t in sorted(meta['terms'], key=ix.df)[:15]:
    d, tf = ix.postings(t)
    assert list(zip(d.tolist(), tf.astype(int).tolist())) == \
        staff.read_a_posting_list(str(SMALL / 'body'), t)
