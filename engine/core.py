"""The search engine: loads the PLAN.md data layout once, answers queries.

Scoring is vectorized: each query term's posting list is decoded with numpy,
its doc ids mapped to doc-table rows (DocTable.rows: a dense id -> row lookup
array), and its contribution added into a dense per-row float64 accumulator
(`acc[rows] += w`; ids are unique within one list, so no np.add.at is needed).
The accumulators (`Acc`) are reused across queries from a pool and remember
which rows they touched, so a query neither allocates nor scans 6.35M-row
arrays: it reads and resets only the rows of its posting lists. Top k uses
partition, with a sampled lower bound on the k-th score first (`topk`).

Ties are broken by ascending doc id everywhere (rows are in id order).

Formulas (N = number of articles in doc_table):
  search_body  cosine: sum_t qtf_t*idf_t * tf_td*idf_t / (|q| * body_norm_d),
               idf_t = log10(N / df_t), |q| = sqrt(sum_t (qtf_t*idf_t)^2) over
               query terms present in the index (terms absent from it have no
               df; |q| does not change the order anyway).
  BM25         sum_t qw_t * idf_t * tf*(k1+1) / (tf + k1*(1 - b + b*dl/avgdl)),
               idf_t = ln(1 + (N - df + 0.5) / (df + 0.5)) (always > 0),
               avgdl = mean of the field's length array over all N articles.
  distinct     sum of qw_t over the distinct query terms the doc contains.
"""
import logging
import math
import os
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np

from . import expand as _expand
from .config import merged
from .doctable import DocTable
from .postings import PostingIndex
from .tokenize import tokenize, tokenize_stem

log = logging.getLogger(__name__)

INDEX_NAMES = ('body', 'title', 'anchor', 'body_stem', 'title_stem', 'anchor_stem')
SIGNALS = ('body', 'title', 'anchor', 'pagerank', 'pageview')


def topk(rows, scores, k):
  """The k best (rows, scores) by score desc, then row (= doc id) asc.
  `rows` must be unique; their order does not matter.

  For long inputs, the k-th best score of an evenly strided sample (of size
  ~sqrt(k * n) >= k) is first used to drop most entries: it is <= the true
  k-th best, so every entry of the exact top k survives and the result is the
  same as without the step (partitioning 1M scores costs ~10 ms, the sample
  and the compare ~1 ms)."""
  if k <= 0 or len(rows) == 0:
    return rows[:0], scores[:0]
  n = len(rows)
  if n > k:
    if n > 16 * k and n > 20000:
      step = max(1, int(n / math.sqrt(k * n)))
      sample = scores[::step]
      if len(sample) >= k:
        lo = -np.partition(-sample, k - 1)[k - 1]
        if lo == lo:  # not NaN
          sel = scores >= lo
          rows, scores = rows[sel], scores[sel]
    if len(rows) > k:
      kth = -np.partition(-scores, k - 1)[k - 1]
      sel = scores >= kth
      rows, scores = rows[sel], scores[sel]
  order = np.lexsort((rows, -scores))[:k]
  return rows[order], scores[order]


class Acc:
  """Dense float64 accumulator over all N doc-table rows that records the
  rows it touched, so nonzero() and clear() cost O(touched), not O(N).

  add(rows, v) is `a[rows] += v` (rows unique within one call), bit for bit.
  The rows of a call whose value was 0 before it are recorded; while every
  added value is > 0, that is exactly the rows touched for the first time
  (sums of positives stay > 0), so the record has no duplicates and equals
  the nonzero rows. If a value <= 0 (or NaN) is ever added, a row could
  return to 0 and be recorded twice, so the record is then deduplicated with
  np.unique and filtered by a != 0. Either way nonzero() returns the same
  set of rows as np.flatnonzero(a), in a different order. The first add
  into a cleared buffer skips the read: 0.0 + v == v for v > 0."""
  __slots__ = ('a', '_parts', '_dup', '_touched')

  def __init__(self, a):
    self.a = a
    self._parts, self._dup, self._touched = [], False, None

  def clean(self):
    """True if nothing was added since the buffer was zeroed."""
    return not self._parts

  def add(self, rows, v, positive=None, fresh=False):
    """a[rows] += v. positive: whether min(v) > 0, if the caller knows it.
    fresh=True: the caller guarantees a[rows] == 0 (e.g. another chunk of
    the first list added since the buffer was zeroed)."""
    if len(rows) == 0:
      return
    a = self.a
    if positive is None:
      positive = bool(np.min(v) > 0)   # False for NaN
    if positive and (fresh or not self._parts):  # a[rows] == 0, and 0.0 + v == v
      a[rows] = v
      self._parts.append(rows)
    else:
      g = a[rows]
      self._parts.append(rows[g == 0])
      g += v
      a[rows] = g
    if not positive:
      self._dup = True
    self._touched = None

  def touched(self):
    """Every row add() changed (a superset of nonzero())."""
    if self._touched is None:
      p = self._parts
      t = p[0] if len(p) == 1 else (np.concatenate(p) if p else np.zeros(0, np.int64))
      if self._dup:
        t = np.unique(t)
      self._parts, self._touched = [t], t
    return self._touched

  def nonzero(self):
    """Rows with a != 0, unique, unordered (sorted when deduplicated)."""
    t = self.touched()
    return t[self.a[t] != 0] if self._dup else t

  def clear(self):
    self.a[self.touched()] = 0
    self._parts, self._dup, self._touched = [], False, None


class AccPool:
  """Zeroed length-N float64 buffers reused across queries and threads
  (Werkzeug may serve each request on a new thread, so this is a shared pool
  under a lock, not thread-local). get() hands out a buffer no other caller
  holds; put() resets the touched rows and returns it to the pool, on the
  `executor` (in the background, after the response) if one is given. get()
  waits for such a pending reset rather than allocate a new buffer. A buffer
  whose query raised is never put back (its state is unknown); it is freed."""

  def __init__(self, n, max_free=8, executor=None):
    self.n, self.max_free, self.executor = n, max_free, executor
    self._free = []
    self._pending = 0
    self._cv = threading.Condition()

  def get(self):
    with self._cv:
      while not self._free and self._pending:
        self._cv.wait()
      a = self._free.pop() if self._free else None
    return Acc(a if a is not None else np.zeros(self.n))

  def _recycle(self, acc, pending):
    a = None
    try:
      acc.clear()
      a = acc.a
    finally:  # a failed reset drops the buffer but still wakes the waiters
      acc.a = None
      with self._cv:
        self._pending -= pending
        if a is not None and len(self._free) < self.max_free:
          self._free.append(a)
        self._cv.notify_all()

  def put(self, acc):
    if self.executor is not None:
      with self._cv:
        self._pending += 1
      try:
        self.executor.submit(self._recycle, acc, 1)
        return
      except RuntimeError:  # executor shut down
        with self._cv:
          self._pending -= 1
    self._recycle(acc, 0)

  def free_buffers(self):
    """The idle buffers (after any pending resets finish)."""
    with self._cv:
      while self._pending:
        self._cv.wait()
      return list(self._free)


def parse_ids(wiki_ids):
  """JSON list of ids (ints or numeric strings) -> int64 array; bad ids -> -1."""
  out = np.full(len(wiki_ids), -1, dtype=np.int64)
  for i, x in enumerate(wiki_ids):
    try:
      if isinstance(x, bool):
        continue
      v = int(x) if not isinstance(x, float) or x.is_integer() else -1
      if 0 <= v < 2 ** 63:
        out[i] = v
    except (TypeError, ValueError, OverflowError):
      pass
  return out


CHUNK = 1 << 18   # posting entries per job when threaded (a 1.3M list -> 5 jobs)


def threads_setting():
  """Worker threads for posting-list jobs: $IR_THREADS, default 2 (the VM has
  2 vCPUs; numpy releases the GIL in the decode/gather/arithmetic). 0 = serial."""
  v = os.environ.get('IR_THREADS', '')
  try:
    return max(0, int(v)) if v != '' else 2
  except ValueError:
    log.warning('bad IR_THREADS=%r, using 2', v)
    return 2


class Candidates:
  """Candidate pool of one query with the per-signal scores (each in [0, 1])."""
  __slots__ = ('rows', 'ids', 'signals', 'info')

  def __init__(self, rows, ids, signals, info):
    self.rows, self.ids, self.signals, self.info = rows, ids, signals, info


class Engine:
  def __init__(self, data_dir, cache_dir=None, threads=None):
    t0 = time.time()
    self.data_dir = data_dir
    if cache_dir is None:
      cache_dir = os.environ.get('IR_CACHE_DIR') or os.path.join(data_dir, 'engine_cache')
    self.dt = DocTable(data_dir, row_lookup=False)
    self.N = self.dt.N
    self.indexes = {}
    for name in INDEX_NAMES:
      d = os.path.join(data_dir, name)
      if os.path.exists(os.path.join(d, 'index.pkl')):
        self.indexes[name] = PostingIndex(d, os.path.join(cache_dir, name))
    self.dt.build_row_lookup()   # after the (possibly first-time) term cache build
    missing = [n for n in INDEX_NAMES if n not in self.indexes]
    if missing:
      log.warning('indexes not found in %s: %s', data_dir, ', '.join(missing))

    dt = self.dt
    # Length arrays per index; stemmed title/anchor lengths are not in PLAN.md,
    # so the unstemmed ones stand in for them (close: tokenize_stem keeps only
    # 7 more words).
    self._lens = {
      'body': dt.body_len, 'body_stem': dt.body_stem_len if dt.body_stem_len is not None else dt.body_len,
      'title': dt.title_len, 'title_stem': dt.title_len,
      'anchor': dt.anchor_len, 'anchor_stem': dt.anchor_len,
    }
    self._avgdl = {n: (float(a.mean()) if a is not None and self.N else 0.0)
                   for n, a in self._lens.items()}
    pr = dt.pagerank
    nzp = pr[pr > 0]
    self._pr_mean = float(nzp.mean()) if len(nzp) else 0.0
    self._pr_den = math.log1p(float(pr.max()) / self._pr_mean) if self._pr_mean else 0.0
    self._pv_den = math.log1p(float(dt.pv.max())) if self.N and dt.pv.max() > 0 else 0.0
    self._warned = set()
    self.threads = threads_setting() if threads is None else int(threads)
    self._executor = (ThreadPoolExecutor(self.threads, thread_name_prefix='ir-terms')
                      if self.threads > 0 else None)
    self._pool = AccPool(self.N, executor=self._executor)
    self.chunk = CHUNK if self._executor is not None else 0
    tokenize_stem('warm up')  # import nltk's Porter stemmer now, not on the first query
    self.load_seconds = time.time() - t0
    if os.environ.get('IR_PREFETCH', '') not in ('', '0'):
      self.start_prefetch()

  def start_prefetch(self):
    """Read every .bin file once in a background thread, so the OS page cache
    (not this process) holds the posting lists and the first queries do not
    wait on a cold persistent disk. Only worth it when the VM has free RAM for
    them; results are never cached. Enable with IR_PREFETCH=1."""
    import threading

    def run():
      t, n = time.time(), 0
      for name, ix in self.indexes.items():
        for f in ix._files:
          try:
            with open(f, 'rb') as fh:
              while True:
                b = fh.read(1 << 24)
                if not b:
                  break
                n += len(b)
          except OSError as e:
            log.warning('prefetch %s: %s', f, e)
      log.info('prefetched %.1f GiB of posting files in %.0f s', n / 2**30, time.time() - t)
    threading.Thread(target=run, name='prefetch', daemon=True).start()

  # ------------------------------------------------------------------ helpers
  def _warn_once(self, msg):
    if msg not in self._warned:
      self._warned.add(msg)
      log.warning(msg)

  def rows_tf(self, index, term, start=0, count=None):
    """Posting list of `term` (entries [start, start + count), default all)
    as (rows, tf); ids not in the doc table dropped."""
    ids, tf = index.postings(term, start, count)
    if len(ids) == 0:
      return ids, tf
    rows = self.dt.rows(ids, sorted_ids=True)
    ok = rows >= 0
    if not ok.all():
      rows, tf = rows[ok], tf[ok]
    return rows, tf

  def rows_of(self, index, term, start=0, count=None):
    """Rows of the docs in `term`'s posting list (no tf decode)."""
    ids = index.doc_ids(term, start, count)
    if len(ids) == 0:
      return ids
    rows = self.dt.rows(ids, sorted_ids=True)
    return rows if rows.min() >= 0 else rows[rows >= 0]

  def field_index(self, field, stem):
    """(index name, tokenizer) for a field; stemmed only if asked and present."""
    if stem and field + '_stem' in self.indexes:
      return field + '_stem', tokenize_stem
    return field, tokenize

  def memory_bytes(self):
    return {'doc_table': self.dt.nbytes(),
            **{n: ix.nbytes() for n, ix in self.indexes.items()}}

  # ------------------------------------------------------------------ scorers
  # A scorer is split into per-term jobs (read + decode + id -> row + the
  # term's score per row; no shared state) and the additions into an `Acc`
  # (see the module docstring), done in query-term order on the calling
  # thread. With IR_THREADS > 0 the jobs run on a shared thread pool while the
  # caller adds the finished ones, so the floating-point sums, and so every
  # result, are the same as when run serially. The *_acc wrappers return a
  # fresh dense array, for tests and tools.
  def _fresh(self):
    return Acc(np.zeros(self.N))

  def _run(self, jobs):
    """Results of `jobs` (callables) in order: computed now on the pool if
    it exists (the caller consumes them while later ones run), else lazily."""
    ex = self._executor
    if ex is None or not jobs:
      return (job() for job in jobs)
    futs = [ex.submit(job) for job in jobs]
    return (f.result() for f in futs)

  def _chunks(self, df):
    """(start, count) ranges splitting a df-entry list into jobs."""
    c = self.chunk
    if not c or df <= c:
      return [(0, None)]
    return [(i, c) for i in range(0, df, c)]

  @staticmethod
  def _add_all(acc, results):
    """Add job results (term index, rows, values, values > 0) in order.
    Chunks of the first list are disjoint and land on zeros (fresh)."""
    clean, first = acc.clean(), None
    for r in results:
      if r is None:
        continue
      ti, rows, v, positive = r
      if first is None:
        first = ti
      acc.add(rows, v, positive, fresh=clean and ti == first)
    return acc

  @staticmethod
  def _result(ti, rows, v):
    if len(rows) == 0:
      return None
    return ti, rows, v, bool(np.min(v) > 0)

  def _bm25_term(self, ti, index, term, df, qw, k1, b, lens, avgdl, start, count):
    rows, tf = self.rows_tf(index, term, start, count)
    if len(rows) == 0:
      return None
    idf = math.log(1.0 + (self.N - df + 0.5) / (df + 0.5))
    if b:
      denom = tf + k1 * (1.0 - b + (b / avgdl) * lens[rows])
    else:
      denom = tf + k1
    return self._result(ti, rows, (qw * idf * (k1 + 1.0)) * tf / denom)

  def bm25_jobs(self, name, terms, k1, b):
    """Jobs -> (rows, BM25 score) of a query dict term -> weight on `name`."""
    index = self.indexes.get(name)
    if index is None:
      return []
    lens, avgdl = self._lens.get(name), self._avgdl.get(name, 0.0)
    if lens is None or avgdl <= 0:
      self._warn_once(f'no lengths for {name}: BM25 without length normalization')
      lens, avgdl, b = None, 1.0, 0.0
    jobs = []
    for ti, (t, qw) in enumerate(terms.items()):
      df = index.df(t)
      if df == 0 or qw == 0:
        continue
      for start, count in self._chunks(df):
        jobs.append(partial(self._bm25_term, ti, index, t, df, qw, k1, b, lens, avgdl,
                            start, count))
    return jobs

  def bm25_into(self, acc, name, terms, k1, b):
    """Add BM25 scores of a query dict term -> weight on index `name` into acc."""
    return self._add_all(acc, self._run(self.bm25_jobs(name, terms, k1, b)))

  def bm25_acc(self, name, terms, k1, b):
    """Dense BM25 scores (length N) of a query dict term -> weight on index `name`."""
    return self.bm25_into(self._fresh(), name, terms, k1, b).a

  def _distinct_term(self, ti, index, term, qw, start, count):
    rows = self.rows_of(index, term, start, count)
    return (ti, rows, qw, qw > 0) if len(rows) else None

  def distinct_jobs(self, name, terms):
    index = self.indexes.get(name)
    if index is None:
      return []
    jobs = []
    for ti, (t, qw) in enumerate(terms.items()):
      if qw == 0:
        continue
      for start, count in self._chunks(index.df(t)):
        jobs.append(partial(self._distinct_term, ti, index, t, qw, start, count))
    return jobs

  def distinct_into(self, acc, name, terms):
    """Add the query weights of the distinct query terms each doc has into acc."""
    return self._add_all(acc, self._run(self.distinct_jobs(name, terms)))

  def distinct_acc(self, name, terms):
    """Dense sum of query weights of the distinct query terms each doc has."""
    return self.distinct_into(self._fresh(), name, terms).a

  def _cosine_term(self, ti, index, term, w, start, count):
    rows, tf = self.rows_tf(index, term, start, count)
    return self._result(ti, rows, w * tf)

  def cosine_body(self, terms, acc=None):
    """(rows, scores) of TF-IDF cosine on body/ for a dict term -> qtf.
    Rows are unique but unordered. `acc` is a zeroed Acc to add into (one
    from the pool); default a fresh one."""
    index = self.indexes.get('body')
    empty = np.zeros(0, np.int64), np.zeros(0)
    if index is None or self.N == 0:
      return empty
    if acc is None:
      acc = self._fresh()
    qnorm2 = 0.0
    jobs = []
    for ti, (t, qtf) in enumerate(terms.items()):
      df = index.df(t)
      if df == 0:
        continue
      idf = math.log10(self.N / df)
      qw = qtf * idf
      if qw <= 0:
        continue
      qnorm2 += qw * qw
      for start, count in self._chunks(df):
        jobs.append(partial(self._cosine_term, ti, index, t, qw * idf, start, count))
    if qnorm2 == 0:
      return empty
    self._add_all(acc, self._run(jobs))
    rows = acc.nonzero()
    if self.dt.body_norm is not None:
      norms = self.dt.body_norm[rows].astype(np.float64)
    else:
      self._warn_once('body_norm.npy missing: cosine scores not length-normalized')
      norms = np.ones(len(rows))
    ok = norms > 0
    rows, norms = rows[ok], norms[ok]
    return rows, acc.a[rows] / (norms * math.sqrt(qnorm2))

  # ------------------------------------------------------------------ the six methods
  def search_body(self, query, k=100):
    acc = self._pool.get()
    rows, scores = topk(*self.cosine_body(Counter(tokenize(query)), acc), k)
    self._pool.put(acc)
    return self.dt.results(rows)

  def _search_distinct(self, name, query):
    terms = dict.fromkeys(tokenize(query), 1)
    if not terms or name not in self.indexes:
      return []
    acc = self._pool.get()
    self.distinct_into(acc, name, terms)
    rows = acc.nonzero()
    order = np.lexsort((rows, -acc.a[rows]))  # most distinct terms, then id asc
    rows = rows[order]
    self._pool.put(acc)
    return self.dt.results(rows)

  def search_title(self, query):
    return self._search_distinct('title', query)

  def search_anchor(self, query):
    return self._search_distinct('anchor', query)

  def get_pagerank(self, wiki_ids):
    vals = self.dt.get_pagerank(parse_ids(wiki_ids))
    # float32 storage; print with 7 significant digits so 0.9 is not 0.8999999761.
    return [float('%.7g' % v) for v in vals.tolist()]

  def get_pageview(self, wiki_ids):
    return [int(v) for v in self.dt.get_pageview(parse_ids(wiki_ids)).tolist()]

  # ------------------------------------------------------------------ search
  def pagerank_signal(self, rows):
    if not self._pr_den:
      return np.zeros(len(rows))
    return np.log1p(self.dt.pagerank[rows].astype(np.float64) / self._pr_mean) / self._pr_den

  def pageview_signal(self, rows):
    if not self._pv_den:
      return np.zeros(len(rows))
    return np.log1p(self.dt.pv[rows].astype(np.float64)) / self._pv_den

  def candidates(self, query, config=None):
    """Candidate pool for `query` with every signal scaled to [0, 1].

    Pool = union of the top cfg['pool_size'] docs by body, by title and by
    anchor score. Scaling: BM25 signals divided by the query's best score in
    that field; 'distinct' signals divided by the total query weight (1.0 =
    every query term present); pagerank/pageview log-scaled by the corpus max.
    """
    cfg = merged(config)
    t0 = time.perf_counter()
    info = {'fields': {}, 'seconds': {}}
    # Start every field's posting-list jobs first (on the thread pool, if
    # any), so title and anchor lists are read while body scores are added.
    work = {}
    for field in ('body', 'title', 'anchor'):
      name, tok = self.field_index(field, cfg['stem'])
      terms = _expand.apply(Counter(tok(query)), self, cfg, field)
      info['fields'][field] = {'index': name, 'terms': dict(terms)}
      distinct = field != 'body' and cfg[field + '_mode'] == 'distinct'
      if distinct:
        jobs = self.distinct_jobs(name, terms)
      else:
        k1, b = (cfg['k1'], cfg['b']) if field == 'body' else (cfg[field + '_k1'], cfg[field + '_b'])
        jobs = self.bm25_jobs(name, terms, k1, b)
      work[field] = (terms, distinct, self._run(jobs))
    accs, scales, pool = {}, {}, []
    for field, (terms, distinct, results) in work.items():
      t = time.perf_counter()
      acc = self._pool.get()
      accs[field] = acc   # put back below; dropped (not reused) if this raises
      self._add_all(acc, results)
      nz = acc.nonzero()
      vals = acc.a[nz]
      if distinct:
        scales[field] = float(sum(terms.values()))
      elif len(nz) == 0:
        scales[field] = 0.0
      else:  # the max over all N rows; any untouched row is 0
        scales[field] = max(0.0, float(vals.max())) if len(nz) < self.N else float(vals.max())
      pool.append(topk(nz, vals, cfg['pool_size'])[0])
      # With threads, a field's time excludes its jobs' share that ran while
      # earlier fields were being added.
      info['seconds'][field] = time.perf_counter() - t
    rows = np.unique(np.concatenate(pool)) if pool else np.zeros(0, np.int64)
    signals = {}
    for field, acc in accs.items():
      scale = scales[field]
      signals[field] = acc.a[rows] / scale if scale > 0 else np.zeros(len(rows))
    for acc in accs.values():
      self._pool.put(acc)
    signals['pagerank'] = self.pagerank_signal(rows)
    signals['pageview'] = self.pageview_signal(rows)
    info['seconds']['total'] = time.perf_counter() - t0
    return Candidates(rows, self.dt.doc_ids[rows], signals, info)

  @staticmethod
  def combine(cands, weights):
    score = np.zeros(len(cands.rows))
    for s in SIGNALS:
      w = weights.get(s, 0.0)
      if w:
        score += w * cands.signals[s]
    return score

  def rank_candidates(self, cands, weights, k=100):
    """Top-k rows of a pool under `weights` (same order `search` returns)."""
    return topk(cands.rows, self.combine(cands, weights), k)

  def search_rows(self, query, config=None):
    """(rows, how) for `search`. Never empty while the corpus is not:
    how = 'ranked'   the normal pool + weighted signals;
          'other_stem'  nothing matched, so the same query was retried with the
                      other tokenizer/index set (stemmed <-> unstemmed; e.g. a
                      query of only "history", which tokenize drops);
          'pagerank' still nothing (no usable tokens, e.g. "of the", or no
                      term in any index): the top k articles by PageRank.
    The staff tester unpacks zip(*results), so an empty list would be recorded
    as a failed query instead of a low score."""
    cfg = merged(config)
    cands = self.candidates(query, cfg)
    if len(cands.rows):
      return self.rank_candidates(cands, cfg['weights'], cfg['k'])[0], 'ranked'
    alt = dict(cfg, stem=not cfg['stem'])
    if any(self.field_index(f, alt['stem']) != self.field_index(f, cfg['stem'])
           for f in ('body', 'title', 'anchor')):
      cands = self.candidates(query, alt)
      if len(cands.rows):
        return self.rank_candidates(cands, alt['weights'], alt['k'])[0], 'other_stem'
    pr = self.dt.pagerank.astype(np.float64)
    rows, _ = topk(np.arange(self.N), pr, cfg['k'])
    return rows, 'pagerank'

  def search(self, query, config=None):
    return self.dt.results(self.search_rows(query, config)[0])
