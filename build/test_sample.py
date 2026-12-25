"""Verify the sample build in data/sample/ against an independent pure-Python count.

  .venv/bin/python final_project/build/test_sample.py [--out DIR] [--synthetic]

Recomputes every expected value straight from assignment2/part15_preprocessed.pkl
with engine.tokenize.tokenize / tokenize_stem (not build_lib.count_terms), then
compares: all doc_table arrays, every posting list of every index (read back
with InvertedIndex.read_a_posting_list), all body norms, and PageRank against
the fake CSV. --synthetic also runs write_postings on a synthetic RDD with a
tf above 65535 and a posting list longer than one .bin file.
"""
import argparse
import gzip
import math
import os
import pickle
import re
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FINAL = os.path.dirname(HERE)
sys.path[:0] = [HERE, FINAL]

import build_lib as bl  # noqa: E402
from engine.tokenize import tokenize, tokenize_stem  # noqa: E402
from run_local import load_sample, JBR  # noqa: E402

FAILS = []


def check(cond, msg):
  if not cond:
    FAILS.append(msg)
    print('FAIL', msg)


def expected(pages):
  ids = sorted(p[0] for p in pages)
  idset = set(ids)
  by_id = {p[0]: p for p in pages}
  exp = {'doc_ids': np.array(ids, np.int32)}
  title_tf, title_stem_tf, body_tf, body_stem_tf = {}, {}, {}, {}
  for p in pages:
    title_tf[p[0]] = Counter(tokenize(p[1]))
    title_stem_tf[p[0]] = Counter(tokenize_stem(p[1]))
    body_tf[p[0]] = Counter(tokenize(p[2]))
    body_stem_tf[p[0]] = Counter(tokenize_stem(p[2]))
  exp['title_len'] = np.array([sum(title_tf[d].values()) for d in ids], np.int32)
  exp['body_len'] = np.array([sum(body_tf[d].values()) for d in ids], np.int32)
  exp['body_stem_len'] = np.array([sum(body_stem_tf[d].values()) for d in ids], np.int32)
  exp['titles'] = [by_id[d][1] for d in ids]

  # anchors: per source page distinct (target, text), no self-links, targets in corpus
  anchor_tf = defaultdict(Counter)
  anchor_stem_tf = defaultdict(Counter)
  for src, _, _, links in pages:
    for tgt, text in set(links):
      if tgt == src or tgt not in idset or not text:
        continue
      anchor_tf[tgt].update(tokenize(text))
      anchor_stem_tf[tgt].update(tokenize_stem(text))
  exp['anchor_len'] = np.array([sum(anchor_tf[d].values()) if d in anchor_tf else 0 for d in ids],
                               np.int32)

  # norms: df over all tokenize body terms, N = number of articles
  N = len(ids)
  df = Counter()
  for c in body_tf.values():
    df.update(c.keys())
  exp['body_norm'] = np.array(
      [math.sqrt(sum((tf * math.log10(N / df[t])) ** 2 for t, tf in body_tf[d].items()))
       for d in ids])

  def postings(per_doc, min_df=1):
    pl = defaultdict(list)
    for d in ids:
      for t, tf in per_doc.get(d, {}).items():
        pl[t].append((d, min(tf, 65535)))
    return {t: l for t, l in pl.items() if len(l) >= min_df}

  exp['post'] = {
    'title': postings(title_tf), 'title_stem': postings(title_stem_tf),
    'anchor': postings(anchor_tf), 'anchor_stem': postings(anchor_stem_tf),
    'body_stem': postings(body_stem_tf, 3),
    'body_full': postings(body_tf, 3),
  }
  exp['body_tf'] = body_tf
  return exp


def check_build(out_dir, pages):
  out = bl.Out(out_dir)
  exp = expected(pages)
  dt = {n: out.load_npy('doc_table/%s.npy' % n) for n in bl.DOC_ARRAYS}
  for n, dtype in bl.DOC_ARRAYS.items():
    check(dt[n].dtype == dtype, '%s dtype %s' % (n, dt[n].dtype))
  check(np.array_equal(dt['doc_ids'], exp['doc_ids']), 'doc_ids')
  for n in ('title_len', 'body_len', 'body_stem_len', 'anchor_len'):
    check(np.array_equal(dt[n], exp[n]), n + ' differs at %d rows' % (dt[n] != exp[n]).sum())
  err = np.abs(dt['body_norm'] - exp['body_norm']) / np.maximum(exp['body_norm'], 1e-9)
  check(err.max() < 1e-6, 'body_norm max rel err %g' % err.max())
  print('body_norm: max relative error vs independent float64 recompute: %.2e' % err.max())

  offsets = out.load_npy('doc_table/title_offsets.npy')
  tb = out.read_bytes('doc_table/titles.bin')
  titles = [tb[offsets[i]:offsets[i + 1]].decode('utf-8') for i in range(len(offsets) - 1)]
  check(titles == exp['titles'], 'titles differ')
  nonascii = [t for t in titles if any(ord(c) > 127 for c in t)]
  print('titles: %d decoded, all equal to the pickle; %d non-ASCII, e.g. %r'
        % (len(titles), len(nonascii), nonascii[:3]))

  # pagerank vs the fake CSV
  pr = {}
  with gzip.open(os.path.join(out_dir, '_build', 'pr', 'part-00000.csv.gz'), 'rt') as f:
    for line in f:
      i, v = line.split(',')
      pr[int(i)] = float(v)
  exp_pr = np.array([pr.get(int(d), 0.0) for d in exp['doc_ids']], np.float32)
  check(np.array_equal(dt['pagerank'], exp_pr), 'pagerank')
  print('pagerank: %d of %d rows non-zero, equal to the CSV' % ((exp_pr > 0).sum(), len(exp_pr)))

  # every posting list of every index, read back through inverted_index_gcp
  for name, want in exp['post'].items():
    idx = bl.read_index(out, name)
    check(set(idx.df) == set(want), '%s vocabulary: %d built, %d expected'
          % (name, len(idx.df), len(want)))
    bad = 0
    for t, pl in want.items():
      got = bl.read_posting_list(out, name, idx, t)
      if got != pl or idx.df.get(t) != len(pl):
        bad += 1
    locs_bare = all('/' not in f for l in idx.posting_locs.values() for f, _ in l)
    check(bad == 0, '%s: %d posting lists differ' % (name, bad))
    check(locs_bare, '%s: posting locations not bare names' % name)
    print('%-12s %6d terms, %7d postings: every list read back equals the independent count'
          % (name, len(want), sum(len(v) for v in want.values())))
  return exp, dt


def hand_checks(out_dir, pages, exp):
  """A few values counted by eye-friendly means (plain regex on the raw text)."""
  out = bl.Out(out_dir)
  by_id = {p[0]: p for p in pages}
  # body_stem tf of 'norway' in the doc with the largest count: count "norway" and
  # "norway's"-style tokens directly in the text (stem('norway') == 'norway').
  idx = bl.read_index(out, 'body_stem')
  pl = bl.read_posting_list(out, 'body_stem', idx, 'norway')
  d, tf = max(pl, key=lambda p: p[1])
  raw = len(re.findall(r"(?<![\w'\-])norway(?![\w\-])", by_id[d][2].lower()))
  print("hand check: body_stem 'norway' doc %d %r tf=%d; regex count of the word 'norway' = %d"
        % (d, by_id[d][1], tf, raw))
  check(tf == raw, 'norway tf')
  # anchor: targets with the most incoming in-corpus links
  idset = set(p[0] for p in pages)
  incoming = defaultdict(list)
  for src, _, _, links in pages:
    for tgt, text in links:
      if tgt in idset:
        incoming[tgt].append((src, text))
  aidx = bl.read_index(out, 'anchor')
  for tgt in sorted(incoming, key=lambda t: -len(incoming[t]))[:2]:
    texts = Counter(text for src, text in set(incoming[tgt]) if src != tgt)
    print('hand check: target %d %r <- %d links (%d distinct per page, non-self): %s'
          % (tgt, by_id[tgt][1], len(incoming[tgt]), sum(texts.values()), dict(texts.most_common(4))))
    for w in tokenize(by_id[tgt][1])[:2]:
      got = dict(bl.read_posting_list(out, 'anchor', aidx, w)).get(tgt, 0)
      want = sum(c * tokenize(t).count(w) for t, c in texts.items())
      print('   anchor tf(%r -> %d) = %d, expected %d' % (w, tgt, got, want))
      check(got == want, 'anchor tf %s %d' % (w, tgt))
  # norm of two docs written out term by term
  ids = list(exp['doc_ids'])
  norms = out.load_npy('doc_table/body_norm.npy')
  N = len(ids)
  df = Counter()
  for c in exp['body_tf'].values():
    df.update(c.keys())
  for d in (pages[0][0], pages[1][0]):
    c = exp['body_tf'][d]
    s = sum((tf * math.log10(N / df[t])) ** 2 for t, tf in c.items())
    print('hand check: norm doc %d %r: %d terms, sqrt(sum)=%.5f, stored %.5f'
          % (d, by_id[d][1], len(c), math.sqrt(s), norms[ids.index(d)]))


def synthetic(tmp_out):
  """write_postings round trip: tf > 65535 is capped, a list spans several .bin files."""
  os.environ.setdefault('JAVA_HOME', JBR)
  spark = bl.make_local_spark(4)
  sc = spark.sparkContext
  bl.ship_code(sc, FINAL, os.path.join(tmp_out, '_code'))
  out = bl.Out(tmp_out)
  n = 400000   # 2.4 MB of postings > BLOCK_SIZE (1,999,998 bytes)
  recs = [(('big', d), 1 + d % 7) for d in range(1, n + 1)]
  recs += [(('huge_tf', 5), 70000), (('huge_tf', 9), 65535), (('small', 3), 2)]
  stats = bl.write_postings(sc.parallelize(recs, 8), out, 'synthetic', 4)
  idx = bl.read_index(out, 'synthetic')
  big = bl.read_posting_list(out, 'synthetic', idx, 'big')
  check(big == [(d, 1 + d % 7) for d in range(1, n + 1)], 'synthetic big list')
  check(len(idx.posting_locs['big']) >= 2, 'big list should span files')
  check(bl.read_posting_list(out, 'synthetic', idx, 'huge_tf') == [(5, 65535), (9, 65535)],
        'tf cap')
  print('synthetic: %s; "big" spans %d files %s; huge tf capped to 65535'
        % (stats, len(idx.posting_locs['big']), idx.posting_locs['big']))
  # duplicate keys: summed with sum_duplicates (anchor), rejected otherwise
  dup = [(('a', 7), 2), (('a', 3), 1), (('a', 7), 5), (('b', 7), 1), (('a', 3), 4), (('c', 1), 1)]
  bl.write_postings(sc.parallelize(dup, 3), out, 'synthetic_dup', 2, min_df=2, sum_duplicates=True)
  idx = bl.read_index(out, 'synthetic_dup')
  got = {w: bl.read_posting_list(out, 'synthetic_dup', idx, w) for w in idx.df}
  check(got == {'a': [(3, 5), (7, 7)]}, 'sum_duplicates / min_df: %s' % got)
  try:
    bl.write_postings(sc.parallelize(dup, 3), out, 'synthetic_dup2', 2)
    check(False, 'duplicate keys were not rejected')
  except Exception as e:
    check('repeated' in str(e), 'unexpected error %s' % str(e)[-300:])
  print('synthetic duplicates: summed to %s with min_df=2; rejected without sum_duplicates' % got)
  spark.stop()


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--out', default=os.path.join(FINAL, 'data', 'sample'))
  ap.add_argument('--synthetic', action='store_true')
  args = ap.parse_args()
  pages = load_sample()
  exp, _ = check_build(args.out, pages)
  hand_checks(args.out, pages, exp)
  if args.synthetic:
    synthetic(os.path.join(args.out, '_build', 'synthetic_test'))
  print('\nALL CHECKS PASSED' if not FAILS else '\n%d FAILURES' % len(FAILS))
  sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
  main()
