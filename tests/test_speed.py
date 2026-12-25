"""Tests of the speed-ups (engine/core.py Acc, AccPool, topk, threaded jobs;
engine/doctable.py row lookup array and joined title decode; ranged posting
reads): each must give exactly what the plain version gives."""
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import make_synth
from engine import doctable
from engine.config import merged
from engine.core import Acc, AccPool, Engine, topk
from engine.doctable import DocTable
from engine.postings import TUPLE_SIZE
from engine.tokenize import tokenize

QUERIES = ['apple', 'apple banana', 'cherry tree orchard', 'apple fruit', 'Orchard History planting',
           'Apple computers phones', 'banana split dessert', 'durian smell', 'xyzzy', 'history']
CFGS = [{}, {'stem': False}, {'title_mode': 'distinct', 'anchor_mode': 'distinct'},
        {'pool_size': 2, 'b': 0.0, 'anchor_b': 0.0}]


def outputs(e):
  """Every public output of an engine on QUERIES, as plain Python values."""
  out = []
  for q in QUERIES:
    out.append(e.search_body(q))
    out.append(e.search_title(q))
    out.append(e.search_anchor(q))
    for cfg in CFGS:
      out.append(e.search(q, cfg))
      c = e.candidates(q, cfg)
      out.append((c.rows.tolist(), c.ids.tolist(), {k: v.tolist() for k, v in c.signals.items()}))
  out.append(e.get_pagerank([50, 7, 999, -1, 'x']))
  out.append(e.get_pageview([50, 7, 999, -1, 'x']))
  return out


@pytest.fixture(scope='module')
def serial(synth_dir):
  return Engine(str(synth_dir), threads=0)


def all_zero(pool):
  return all(not a.any() for a in pool.free_buffers())


# ----------------------------------------------------------------- doc table rows
def test_row_lookup_matches_searchsorted(synth_dir, monkeypatch):
  dt = DocTable(str(synth_dir))
  assert dt.row_of is not None and len(dt.row_of) == 51 and dt.row_of.dtype == np.int32
  monkeypatch.setattr(doctable, 'ROW_LUT_MAX_ID', 0)
  ref = DocTable(str(synth_dir))
  assert ref.row_of is None
  rng = np.random.default_rng(0)
  probes = [[50, 7, 8, 1000, -1], [], [7], [-5], [2 ** 40], list(range(-3, 60)),
            rng.integers(-10, 80, 500).tolist()]
  for ids in probes:
    got = dt.rows(ids)
    assert got.dtype == np.int64
    assert got.tolist() == ref.rows(ids).tolist(), ids
  for ids in ([7, 10, 20, 30, 40, 50], [0, 7, 51, 99], [10, 50, 51], [-2, 7]):
    assert dt.rows(ids, sorted_ids=True).tolist() == ref.rows(ids).tolist(), ids


# ----------------------------------------------------------------- Acc
@pytest.mark.parametrize('seed', range(8))
def test_acc_matches_dense(seed):
  rng = np.random.default_rng(seed)
  n = 1000
  a = Acc(np.zeros(n))
  ref = np.zeros(n)
  for i in range(6):
    rows = np.sort(rng.choice(n, rng.integers(0, 400), replace=False)).astype(np.int64)
    kind = rng.integers(0, 4) if seed >= 4 else 0
    if kind == 0:
      v = rng.random(len(rows)) + 0.01
    elif kind == 1:
      v = rng.normal(size=len(rows))          # negatives: rows may return to 0
    elif kind == 2:
      v = -ref[rows]                          # exactly back to 0
    else:
      v = float(rng.integers(1, 3))           # scalar, like distinct
    if seed % 2 and i == 0 and kind == 0:    # first list in two disjoint fresh chunks
      h = len(rows) // 2
      a.add(rows[:h], v[:h], fresh=True)
      a.add(rows[h:], v[h:], fresh=True)
    else:
      a.add(rows, v)
    ref[rows] += v
  nz = a.nonzero()
  assert len(np.unique(nz)) == len(nz)
  assert sorted(nz.tolist()) == np.flatnonzero(ref).tolist()
  assert np.array_equal(a.a, ref)            # bit-identical sums
  a.clear()
  assert not a.a.any() and a.clean() and len(a.nonzero()) == 0


def test_acc_pool_reuse_and_reset():
  for ex in (None, ThreadPoolExecutor(2)):
    pool = AccPool(100, max_free=2, executor=ex)
    accs = [pool.get() for _ in range(3)]
    for i, acc in enumerate(accs):
      acc.add(np.array([i, 50 + i]), np.array([1.0, 2.0]))
    bufs = [acc.a for acc in accs]
    for acc in accs:
      pool.put(acc)
    free = pool.free_buffers()
    assert len(free) == 2 and all(any(f is b for b in bufs) for f in free)
    assert all_zero(pool)
    assert pool.get().a is not None


def test_failed_query_does_not_return_dirty_buffer(synth_dir, monkeypatch):
  e = Engine(str(synth_dir), threads=2)
  before = outputs(e)
  calls = []
  orig = e.rows_tf

  def boom(index, term, start=0, count=None):
    calls.append(term)
    if len(calls) == 2:
      raise RuntimeError('disk error')
    return orig(index, term, start, count)
  monkeypatch.setattr(e, 'rows_tf', boom)
  with pytest.raises(RuntimeError):
    e.candidates('apple banana cherry', {'stem': False})
  monkeypatch.undo()
  assert all_zero(e._pool)
  assert outputs(e) == before


# ----------------------------------------------------------------- topk
@pytest.mark.parametrize('n,k,levels', [(30000, 500, 0), (30000, 500, 7), (200000, 100, 50),
                                        (25000, 1, 3), (50000, 2000, 0), (10, 3, 0)])
def test_topk_prefilter_exact(n, k, levels):
  rng = np.random.default_rng(n + k)
  rows = rng.permutation(n * 3)[:n].astype(np.int64)
  scores = rng.random(n) if not levels else rng.integers(0, levels, n).astype(np.float64)
  if n > 100:
    scores[::97] = 0.0
  got_r, got_s = topk(rows, scores, k)
  order = np.lexsort((rows, -scores))[:k]
  assert got_r.tolist() == rows[order].tolist()
  assert got_s.tolist() == scores[order].tolist()


# ----------------------------------------------------------------- ranged reads
def test_ranged_reads_match_full(synth_dir, eng):
  for name, ix in eng.indexes.items():
    for i in range(ix.n_terms):
      t = ix._terms[i].decode('utf-8')
      full = ix.read_bytes(t)
      df = ix.df(t)
      assert len(full) == df * TUPLE_SIZE
      for start in range(df + 1):
        for count in (1, 2, 3, None):
          b = ix.read_bytes(t, start * TUPLE_SIZE, None if count is None else count * TUPLE_SIZE)
          end = len(full) if count is None else (start + count) * TUPLE_SIZE
          assert b == full[start * TUPLE_SIZE:end], (name, t, start, count)
      d, tf = ix.postings(t, 1, 2)
      d0, tf0 = ix.postings(t)
      assert d.tolist() == d0[1:3].tolist() and tf.tolist() == tf0[1:3].tolist()


# ----------------------------------------------------------------- threads
@pytest.mark.parametrize('threads,chunk', [(1, 0), (2, 1), (4, 2), (3, 1 << 18)])
def test_threaded_equals_serial(synth_dir, serial, threads, chunk):
  e = Engine(str(synth_dir), threads=threads)
  e.chunk = chunk
  assert outputs(e) == outputs(serial)
  assert all_zero(e._pool)


def test_concurrent_queries(synth_dir, serial):
  """Many request threads at once (as Werkzeug serves them) share the pool
  and the job threads; every answer must equal the serial one."""
  e = Engine(str(synth_dir), threads=2)
  e.chunk = 1
  jobs = [(q, cfg) for q in QUERIES for cfg in CFGS] * 4
  want = {(q, i): serial.search(q, cfg) for q in QUERIES for i, cfg in enumerate(CFGS)}
  want_body = {q: serial.search_body(q) for q in QUERIES}
  want_anchor = {q: serial.search_anchor(q) for q in QUERIES}
  errors = []
  start = threading.Barrier(16)

  def worker(w):
    try:
      start.wait()
      for j, (q, cfg) in enumerate(jobs[w::16]):
        assert e.search(q, cfg) == want[(q, CFGS.index(cfg))]
        assert e.search_body(q) == want_body[q]
        assert e.search_anchor(q) == want_anchor[q]
    except Exception as ex:  # noqa: BLE001
      errors.append(ex)
  ts = [threading.Thread(target=worker, args=(w,)) for w in range(16)]
  for t in ts:
    t.start()
  for t in ts:
    t.join()
  assert not errors, errors[:3]
  assert all_zero(e._pool)
  assert len(e._pool.free_buffers()) <= e._pool.max_free


def test_threads_setting(monkeypatch, synth_dir):
  from engine.core import threads_setting
  monkeypatch.setenv('IR_THREADS', '0')
  assert threads_setting() == 0 and Engine(str(synth_dir))._executor is None
  monkeypatch.setenv('IR_THREADS', '3')
  assert threads_setting() == 3
  monkeypatch.setenv('IR_THREADS', 'abc')
  assert threads_setting() == 2
  monkeypatch.delenv('IR_THREADS')
  assert threads_setting() == 2


# ----------------------------------------------------------------- titles
def test_joined_titles_match_per_title(eng, tmp_path):
  dt = eng.dt
  rng = np.random.default_rng(3)
  for n in (255, 256, 1000):
    rows = rng.integers(0, dt.N, n)
    per = [dt.title(r) for r in rows.tolist()]
    assert dt.titles(rows) == per
    assert dt._titles_joined(rows) == per
  # Invalid UTF-8 in a title: the joined decode bails out, the per-title one
  # (with 'replace') is used, same as before.
  docs = {i: (f'T{i}', 'body text') for i in range(1, 5)}
  out = make_synth.build(tmp_path / 'd', docs=docs, anchors=[], pagerank={}, pageviews={})
  tb = out / 'doc_table' / 'titles.bin'
  blob = bytearray(tb.read_bytes())
  blob[1] = 0xC3   # 'T1' -> 'T\xc3': truncated 2-byte sequence
  tb.write_bytes(bytes(blob))
  d2 = DocTable(str(out))
  rows = np.arange(1000) % 4
  assert d2._titles_joined(rows) is None
  assert d2.titles(rows) == [d2.title(r) for r in rows.tolist()]
  assert d2.title(0) == 'T\ufffd'
