"""Engine tests on the hand-made corpus of tests/make_synth.py (N = 6).

Tokenized bodies (tokenize; "history", "of", "the" are stopwords):
   7: orchard apple tree planting          (len 4)
  10: apple apple banana cherry            (len 4)
  20: banana dessert cherry cherry         (len 4)
  30: cherry tree apple orchard            (len 4)
  40: durian fruit smell strong durian     (len 5)
  50: apple company computers phones apple apple (len 6)
avgdl = 27/6 = 4.5. Full df: apple 4, cherry 3, banana/orchard/tree 2, rest 1.
body/ keeps only df >= 2; body_norm covers every term.
"""
import math
import os
import shutil
from collections import Counter

import numpy as np
import pytest

import make_synth
from engine.config import merged
from engine.core import Engine, topk
from engine.postings import PostingIndex
from engine.tokenize import tokenize, tokenize_stem

L = math.log10
N = 6


def ids(res):
  return [i for i, _ in res]


# ----------------------------------------------------------------- postings
def test_posting_lists_span_files(synth_dir, eng):
  body = eng.indexes['body']
  assert len([f for f in os.listdir(synth_dir / 'body') if f.endswith('.bin')]) == 3  # 78 bytes, 30-byte blocks
  assert body._loc_ptr[1:].max() > 0
  spans = np.diff(body._loc_ptr)
  assert spans.max() >= 2, 'test corpus should have a list split across files'
  d, tf = body.postings('apple')
  assert d.tolist() == [7, 10, 30, 50] and tf.tolist() == [1, 2, 1, 3]
  d, tf = body.postings('cherry')
  assert d.tolist() == [10, 20, 30] and tf.tolist() == [1, 2, 1]
  assert body.df('apple') == 4 and body.df('durian') == 0  # df 1: filtered
  assert len(body.postings('nosuchterm')[0]) == 0


def test_postings_match_staff_reader(synth_dir, eng, monkeypatch):
  import inverted_index_gcp
  from inverted_index_gcp import InvertedIndex
  # The staff reader needs the BLOCK_SIZE the files were written with (body/
  # uses 30 bytes here); ours takes chunk sizes from the file sizes.
  for name in ('body', 'title', 'anchor', 'body_stem'):
    monkeypatch.setattr(inverted_index_gcp, 'BLOCK_SIZE', 30 if name == 'body' else 1999998)
    staff = InvertedIndex.read_index(str(synth_dir / name), 'index')
    ix = eng.indexes[name]
    assert ix.n_terms == len(staff.posting_locs)
    for w in staff.posting_locs:
      d, tf = ix.postings(w)
      assert list(zip(d.tolist(), tf.astype(int).tolist())) == \
          staff.read_a_posting_list(str(synth_dir / name), w), (name, w)


def test_term_cache_reused(synth_dir, eng):
  meta = synth_dir / 'engine_cache' / 'body' / 'meta.json'
  assert meta.exists()
  e2 = Engine(str(synth_dir))
  assert e2.indexes['body'].postings('apple')[0].tolist() == [7, 10, 30, 50]
  assert e2.search_body('apple cherry') == eng.search_body('apple cherry')


def test_unicode_and_unknown_ids_in_postings(tmp_path, eng):
  make_synth.write_index(tmp_path / 'x', {10: ['zeta', 'café'], 999: ['zeta'], 40: ['zeta']})
  ix = PostingIndex(str(tmp_path / 'x'))
  rows, tf = eng.rows_tf(ix, 'zeta')
  assert eng.dt.doc_ids[rows].tolist() == [10, 40]  # 999 is not an article
  assert ix.postings('café')[0].tolist() == [10]


def test_tf_capped_at_65535(tmp_path, eng):
  make_synth.write_index(tmp_path / 'big', {10: ['w'] * 70000})
  ix = PostingIndex(str(tmp_path / 'big'))
  assert ix.postings('w')[1].tolist() == [65535]


# ----------------------------------------------------------------- doc table
def test_doc_table(eng):
  dt = eng.dt
  assert dt.doc_ids.tolist() == [7, 10, 20, 30, 40, 50]
  assert dt.rows([50, 7, 8, 1000, -1]).tolist() == [5, 0, -1, -1, -1]
  assert dt.titles(dt.rows([40, 10])) == ['Durián', 'Apple Banana']
  assert dt.pv.tolist() == [100, 5000, 20, 0, 0, 123456789012]


def test_get_pagerank(eng):
  assert eng.get_pagerank([50, 40, 10, 12345, '7', 30]) == [3.5, 0.0, 2.0, 0.0, 0.5, 0.25]
  assert all(isinstance(v, float) for v in eng.get_pagerank([50, 40, 999]))
  assert eng.get_pagerank([None, 'abc', 1.5, -3, 10.0]) == [0.0, 0.0, 0.0, 0.0, 2.0]


def test_get_pageview(eng):
  assert eng.get_pageview([50, 30, 1000, 7, -5, 'abc', 40]) == [123456789012, 0, 77, 100, 0, 0, 0]
  assert all(type(v) is int for v in eng.get_pageview([50, 1, 2]))


# ----------------------------------------------------------------- search_body
def test_cosine_hand_values(eng):
  # Query "apple": |q| = idf_a, so score = tf * idf_a / norm_d.
  a, b, c, o, t, one = L(6 / 4), L(6 / 2), L(6 / 3), L(6 / 2), L(6 / 2), L(6)
  exp = {
    10: 2 * a / math.sqrt((2 * a) ** 2 + b ** 2 + c ** 2),
    50: 3 * a / math.sqrt((3 * a) ** 2 + 3 * one ** 2),
    30: a / math.sqrt(c ** 2 + t ** 2 + a ** 2 + o ** 2),
    7: a / math.sqrt(o ** 2 + a ** 2 + t ** 2 + one ** 2),
  }
  assert [round(v, 6) for v in (exp[10], exp[50], exp[30], exp[7])] == \
      [0.529555, 0.364923, 0.231836, 0.168524]
  rows, scores = eng.cosine_body(Counter(['apple']))
  got = dict(zip(eng.dt.doc_ids[rows].tolist(), scores.tolist()))
  assert got.keys() == exp.keys()
  for d in exp:
    assert got[d] == pytest.approx(exp[d], rel=1e-6)
  assert ids(eng.search_body('apple')) == ['10', '50', '30', '7']


def _ref_cosine(query):
  """Brute force from the raw docs (independent of the index)."""
  body = {d: tokenize(make_synth.DOCS[d][1]) for d in make_synth.DOCS}
  df_all = Counter(w for toks in body.values() for w in set(toks))
  kept = {w for w, n in df_all.items() if n >= 2}  # body/ filter of the corpus
  idf = {w: L(N / n) for w, n in df_all.items()}
  q = Counter(w for w in tokenize(query) if w in kept)
  qn = math.sqrt(sum((n * idf[w]) ** 2 for w, n in q.items()))
  out = {}
  for d, toks in body.items():
    tf = Counter(toks)
    dn = math.sqrt(sum((n * idf[w]) ** 2 for w, n in tf.items()))
    dot = sum(n * idf[w] * tf[w] * idf[w] for w, n in q.items() if w in tf)
    if dot > 0:
      out[d] = dot / (qn * dn)
  return sorted(out.items(), key=lambda x: (-x[1], x[0]))


@pytest.mark.parametrize('q', ['apple cherry', 'banana banana tree', 'Cherry orchard apple durian',
                               'history of the orchard'])
def test_cosine_matches_brute_force(eng, q):
  ref = _ref_cosine(q)
  rows, scores = topk(*eng.cosine_body(Counter(tokenize(q))), 100)
  assert eng.dt.doc_ids[rows].tolist() == [d for d, _ in ref]
  assert scores.tolist() == pytest.approx([s for _, s in ref], rel=1e-6)


def test_search_body_empty(eng):
  assert eng.search_body('') == []
  assert eng.search_body('of the history') == []   # all stopwords
  assert eng.search_body('durian') == []           # df 1: not in body/


def test_search_body_top_100_only(tmp_path):
  docs = {i: (f'T{i}', ('common word ' * (i % 5 + 1) if i % 2 == 0 else 'other text ') + f'u{i}x')
          for i in range(1, 251)}
  out = make_synth.build(tmp_path / 'd', docs=docs, anchors=[], pagerank={}, pageviews={})
  e = Engine(str(out))
  res = e.search_body('common')
  assert len(res) == 100
  assert len(e.search_title('t17')) == 1


# ----------------------------------------------------------------- BM25
def test_bm25_hand_values(eng):
  idf_b = math.log(1 + (6 - 2 + 0.5) / (2 + 0.5))   # ln 2.8
  acc = eng.bm25_acc('body', {'banana': 1}, 1.2, 0.75)
  s = 1 * 2.2 / (1 + 1.2 * (0.25 + 0.75 * 4 / 4.5)) * idf_b
  assert round(s, 6) == 1.078649
  got = {int(eng.dt.doc_ids[r]): acc[r] for r in np.flatnonzero(acc)}
  assert got == pytest.approx({10: s, 20: s})

  idf_a = math.log(1 + 2.5 / 4.5)
  exp = {50: 6.6 / 4.5 * idf_a, 10: 4.4 / 3.1 * idf_a, 7: 2.2 / 2.1 * idf_a, 30: 2.2 / 2.1 * idf_a}
  assert [round(exp[d], 6) for d in (50, 10, 7)] == [0.648021, 0.627117, 0.462872]
  acc = eng.bm25_acc('body', {'apple': 1}, 1.2, 0.75)
  got = {int(eng.dt.doc_ids[r]): acc[r] for r in np.flatnonzero(acc)}
  assert got == pytest.approx(exp)
  cfg = {'stem': False, 'weights': {'body': 1, 'title': 0, 'anchor': 0, 'pagerank': 0, 'pageview': 0}}
  assert ids(eng.search('apple', cfg)) == ['50', '10', '7', '30']  # tie 7/30 -> id asc
  # b = 0: no length normalization; qw scales linearly.
  acc0 = eng.bm25_acc('body', {'apple': 2}, 1.2, 0.0)
  assert acc0[eng.dt.rows([50])[0]] == pytest.approx(2 * idf_a * 3 * 2.2 / (3 + 1.2))


def _ref_bm25(field_tokens, index_terms, lens, q, k1, b):
  """Brute-force BM25 over {doc: tokens}; df counted from the tokens."""
  avgdl = sum(lens.values()) / N
  df = Counter(w for toks in field_tokens.values() for w in set(toks))
  out = Counter()
  for d, toks in field_tokens.items():
    tf = Counter(toks)
    for w, qw in q.items():
      if w in tf and w in index_terms:
        idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
        out[d] += qw * idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * lens[d] / avgdl))
  return out


def _ref_search(query, cfg):
  """Reference for search(): pool = union of top pool_size per field; signals as documented."""
  cfg = merged(cfg)
  D = make_synth.DOCS
  tok = tokenize_stem if cfg['stem'] else tokenize
  body = {d: tok(D[d][1]) for d in D}
  title = {d: tok(D[d][0]) for d in D}
  anchor = make_synth.anchor_tokens(D, make_synth.ANCHORS, tok)
  anchor = {d: anchor.get(d, []) for d in D}
  q = Counter(tok(query))
  kept_body = set(w for w, n in Counter(w for t in body.values() for w in set(t)).items()
                  if n >= (1 if cfg['stem'] else 2))
  lens_b = {d: len(body[d]) for d in D}
  lens_t = {d: len(tokenize(D[d][0])) for d in D}   # engine uses unstemmed title/anchor lengths
  lens_a = {d: len(make_synth.anchor_tokens(D, make_synth.ANCHORS, tokenize).get(d, [])) for d in D}
  f = {'body': _ref_bm25(body, kept_body, lens_b, q, cfg['k1'], cfg['b'])}
  for name, toks, lens in (('title', title, lens_t), ('anchor', anchor, lens_a)):
    vocab = {w for t in toks.values() for w in t}
    if cfg[name + '_mode'] == 'distinct':
      tot = sum(q.values())
      f[name] = Counter({d: sum(qw for w, qw in q.items() if w in set(t)) / tot for d, t in toks.items()})
    else:
      f[name] = _ref_bm25(toks, vocab, lens, q, cfg[name + '_k1'], cfg[name + '_b'])
      mx = max(f[name].values(), default=0)
      f[name] = Counter({d: v / mx for d, v in f[name].items()}) if mx else Counter()
  mx = max(f['body'].values(), default=0)
  f['body'] = Counter({d: v / mx for d, v in f['body'].items()}) if mx else Counter()
  pool = set()
  for s in f.values():
    pos = sorted((d for d in s if s[d] > 0), key=lambda d: (-s[d], d))
    pool |= set(pos[:cfg['pool_size']])
  pr = make_synth.PAGERANK
  pr_mean = sum(pr.values()) / len(pr)
  pv = make_synth.PAGEVIEWS
  w = cfg['weights']
  score = {}
  for d in pool:
    score[d] = (w['body'] * f['body'][d] + w['title'] * f['title'][d] + w['anchor'] * f['anchor'][d]
                + w['pagerank'] * math.log1p(pr.get(d, 0) / pr_mean) / math.log1p(max(pr.values()) / pr_mean)
                + w['pageview'] * math.log1p(pv.get(d, 0) if d in D else 0) / math.log1p(max(pv.values())))
  return [str(d) for d, _ in sorted(score.items(), key=lambda x: (-x[1], x[0]))][:cfg['k']]


CFGS = [
  {},
  {'stem': False},
  {'title_mode': 'distinct', 'anchor_mode': 'distinct'},
  {'k1': 2.0, 'b': 0.3, 'weights': {'pagerank': 1.0, 'pageview': 0.0}},
  {'pool_size': 2, 'weights': {'title': 0.0, 'anchor': 2.0}},
  {'stem': False, 'title_b': 0.0, 'anchor_k1': 0.5, 'weights': {'pageview': 1.0}},
]


@pytest.mark.parametrize('cfg', CFGS)
@pytest.mark.parametrize('q', ['apple', 'apple banana', 'cherry tree orchard', 'apple fruit',
                               'Orchard History planting', 'Apple computers phones'])
def test_search_matches_reference(eng, q, cfg):
  assert ids(eng.search(q, cfg)) == _ref_search(q, cfg)


def test_signals_and_rerank(eng):
  c = eng.candidates('apple banana cherry')
  assert set(c.signals) == {'body', 'title', 'anchor', 'pagerank', 'pageview'}
  for s in c.signals.values():
    assert len(s) == len(c.rows) and (s >= 0).all() and (s <= 1 + 1e-12).all()
  assert c.signals['body'].max() == pytest.approx(1.0)
  r = eng.dt.rows([50])[0]
  i = int(np.searchsorted(c.rows, r))
  assert c.signals['pageview'][i] == pytest.approx(1.0)
  assert c.signals['pagerank'][i] == pytest.approx(1.0)
  rng = np.random.default_rng(1)
  for _ in range(20):
    w = dict(zip(['body', 'title', 'anchor', 'pagerank', 'pageview'], rng.random(5).tolist()))
    rows, _ = eng.rank_candidates(c, w)
    assert eng.dt.results(rows) == eng.search('apple banana cherry', {'weights': w})


def test_stem_fields_and_fallback(synth_dir, tmp_path, eng):
  c = eng.candidates('history apple')
  assert c.info['fields']['body']['index'] == 'body_stem'
  assert 'histori' in c.info['fields']['body']['terms']
  # Without the stemmed indexes, stem=True falls back to the unstemmed ones.
  d = tmp_path / 'nostem'
  shutil.copytree(synth_dir, d, ignore=shutil.ignore_patterns('engine_cache'))
  for n in ('body_stem', 'title_stem', 'anchor_stem'):
    shutil.rmtree(d / n)
  e = Engine(str(d))
  c = e.candidates('history apple')
  assert {f['index'] for f in c.info['fields'].values()} == {'body', 'title', 'anchor'}
  assert ids(e.search('apple', {'stem': True})) == ids(e.search('apple', {'stem': False}))


def test_search_never_empty(eng):
  # "history" alone: tokenize drops it, tokenize_stem keeps it.
  rows, how = eng.search_rows('history', {'stem': False})
  assert how == 'other_stem' and eng.dt.doc_ids[rows].tolist()[0] == 7
  rows, how = eng.search_rows('history')
  assert how == 'ranked'
  # No usable token at all -> PageRank order, all 6 docs (k = 100 > N).
  rows, how = eng.search_rows('of the and')
  assert how == 'pagerank'
  assert eng.dt.doc_ids[rows].tolist() == [50, 10, 20, 7, 30, 40]
  assert len(eng.search('xyzzy plugh')) == 6
  assert len(eng.search('ab')) == 6


def test_query_expansion_hook(eng):
  calls = []

  def exp(terms, engine, cfg, field):
    calls.append(field)
    terms = dict(terms)
    if field == 'body':
      terms['durian'] = 0.5
    return terms
  c = eng.candidates('apple', {'expand': exp})
  assert calls == ['body', 'title', 'anchor']
  assert eng.dt.rows([40])[0] in c.rows   # reached only through the expansion
  assert c.info['fields']['body']['terms'] == {'appl': 1, 'durian': 0.5}


# ----------------------------------------------------------------- title / anchor
def test_search_title(eng):
  assert ids(eng.search_title('apple banana')) == ['10', '20', '50']
  assert ids(eng.search_title('banana banana split')) == ['20', '10']
  assert ids(eng.search_title('Orchard history')) == ['7']
  assert eng.search_title('history') == []
  assert eng.search_title('nothing here') == []
  assert eng.search_title('Durián') == [('40', 'Durián')]
  assert eng.search_title('apple') == [('10', 'Apple Banana'), ('50', 'Apple Inc')]


def test_search_anchor(eng):
  # anchor tokens per target: 20 banana split dessert; 10 apple x3 fruit;
  # 30 cherry x2 tree; 50 apple computers; 7 orchard. Target 999 dropped.
  assert ids(eng.search_anchor('apple fruit')) == ['10', '50']
  assert ids(eng.search_anchor('apple apple')) == ['10', '50']        # distinct, not tf
  assert ids(eng.search_anchor('cherry dessert')) == ['20', '30']     # tie -> id asc
  assert ids(eng.search_anchor('cherry tree apple')) == ['30', '10', '50']
  assert eng.search_anchor('missing page') == []


def test_title_anchor_return_all(tmp_path):
  docs = {i: (f'Common {i}', 'body text') for i in range(1, 501)}
  anchors = [(1, i, 'common link') for i in range(2, 501)]
  e = Engine(str(make_synth.build(tmp_path / 'd', docs=docs, anchors=anchors, pagerank={}, pageviews={})))
  assert ids(e.search_title('common')) == [str(i) for i in range(1, 501)]
  assert len(e.search_anchor('common link')) == 499
