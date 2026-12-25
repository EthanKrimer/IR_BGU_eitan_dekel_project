"""Spark build of the final-project indexes and per-article tables.

Produces, under one output root (a local dir or gs://bucket/prefix/), the
PLAN.md "Data formats" layout except `body/` (copied from the A3 index) and
`pv/` (page-views agent):

  title/ anchor/ body_stem/ title_stem/ anchor_stem/   posting indexes
  doc_table/                                           per-article arrays

Runs unchanged on Dataproc 2.0 (Python 3.8, Spark 3.1) and on local Spark, so
keep it free of 3.9+ syntax and APIs. Executors need this file,
`inverted_index_gcp.py` and the `engine` package (just `engine/tokenize.py`)
on their path: see `ship_code`.

Stages (each one independent, so a failed run can resume):
  titles      doc_ids, titles.bin, title_offsets, title_len; title/, title_stem/
  anchor      anchor/, anchor_stem/, anchor_len          (needs doc_ids.npy)
  body_stats  body_len, body_stem_len                    (needs doc_ids.npy)
  body_stem   body_stem/ (df >= 3)
  body_full   body_full/ (unstemmed, df >= 3; replaces the A3 body/ after validation)
  body_norm   body_norm                                  (needs doc_ids.npy)
  pagerank    pagerank                                   (needs doc_ids.npy)
"""
import hashlib
import io
import itertools
import math
import os
import pickle
import struct
import subprocess
import sys
import time
import zipfile
import zlib
from array import array
from collections import Counter, defaultdict
from operator import add

import numpy as np

from engine.tokenize import (RE_WORD, ALL_STOPWORDS, SEARCH_STOPWORDS, stem, stem_cached,
                             tokenize, tokenize_stem)
import inverted_index_gcp
from inverted_index_gcp import InvertedIndex

POSTING_NAMES = ('title', 'title_stem', 'anchor', 'anchor_stem', 'body_stem', 'body_full')
DOC_TABLE = 'doc_table'


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
def log(*args):
  print(time.strftime('%H:%M:%S'), *args, flush=True)


# --------------------------------------------------------------------------
# Output location: a local directory or gs://bucket/prefix/
# --------------------------------------------------------------------------
class Out:
  """Driver-side reads and writes under the output root.

  Posting folders are written by executors through `inverted_index_gcp`,
  which wants (base_dir, bucket_name): for GCS base_dir is the path inside
  the bucket ('final/title'), for a local root it is the local folder.
  """

  def __init__(self, root):
    self.root = root
    if root.startswith('gs://'):
      rest = root[len('gs://'):]
      self.bucket_name, _, prefix = rest.partition('/')
      self.prefix = prefix.strip('/')
      if not self.prefix:
        raise ValueError('refusing to write at the bucket root: give gs://bucket/<prefix>/')
      self.local = False
      self._bucket = None
    else:
      self.bucket_name = None
      self.prefix = os.path.abspath(root)
      self.local = True

  def _join(self, rel):
    return '/'.join(p for p in (self.prefix, rel.strip('/')) if p) if not self.local \
        else os.path.join(self.prefix, rel)

  def bucket(self):
    if self._bucket is None:
      self._bucket = inverted_index_gcp.get_bucket(self.bucket_name)
    return self._bucket

  def posting_target(self, name):
    """(base_dir, bucket_name) for InvertedIndex read/write of folder `name`."""
    return self._join(name), self.bucket_name

  def url(self, rel=''):
    if self.local:
      return self._join(rel)
    return 'gs://%s/%s' % (self.bucket_name, self._join(rel))

  def makedirs(self, rel):
    if self.local:
      os.makedirs(self._join(rel), exist_ok=True)

  def write_bytes(self, rel, data):
    if self.local:
      path = self._join(rel)
      os.makedirs(os.path.dirname(path), exist_ok=True)
      with open(path, 'wb') as f:
        f.write(data)
    else:
      self.bucket().blob(self._join(rel)).upload_from_string(
          data, content_type='application/octet-stream')

  def read_bytes(self, rel):
    if self.local:
      with open(self._join(rel), 'rb') as f:
        return f.read()
    return self.bucket().blob(self._join(rel)).download_as_bytes()

  def exists(self, rel):
    if self.local:
      return os.path.exists(self._join(rel))
    return self.bucket().blob(self._join(rel)).exists()

  def save_npy(self, rel, arr):
    buf = io.BytesIO()
    np.save(buf, arr)
    self.write_bytes(rel, buf.getvalue())
    log('saved %s  %s %s  %.1f MB' % (self.url(rel), arr.dtype, arr.shape, buf.tell() / 2**20))

  def load_npy(self, rel):
    return np.load(io.BytesIO(self.read_bytes(rel)))

  def sizes(self):
    """[(folder, n_files, bytes)] for the top-level folders under the root."""
    out = defaultdict(lambda: [0, 0])
    if self.local:
      for dirpath, _, files in os.walk(self.prefix):
        rel = os.path.relpath(dirpath, self.prefix)
        top = rel.split(os.sep)[0]
        if top == '.' or top.startswith('_'):
          continue
        for fn in files:
          out[top][0] += 1
          out[top][1] += os.path.getsize(os.path.join(dirpath, fn))
    else:
      client = self.bucket().client
      for b in client.list_blobs(self.bucket_name, prefix=self.prefix + '/'):
        top = b.name[len(self.prefix) + 1:].split('/')[0]
        out[top][0] += 1
        out[top][1] += b.size
    return sorted((k, v[0], v[1]) for k, v in out.items())


def size_report(out):
  rows = out.sizes()
  total = 0
  for name, n, size in rows:
    total += size
    print('%10.2f MiB  %6d files  %s' % (size / 2**20, n, out.url(name)))
  print('%10.2f MiB  total  %s' % (total / 2**20, out.url()))
  return rows


# --------------------------------------------------------------------------
# Spark setup
# --------------------------------------------------------------------------
def make_engine_zip(tokenize_py, zip_path):
  """Zip `engine/tokenize.py` with an empty `engine/__init__.py`.

  An empty __init__ keeps executors independent of whatever the engine
  package imports; a bare tokenize.py on sys.path would shadow the stdlib
  `tokenize` module, hence the package.
  """
  with zipfile.ZipFile(zip_path, 'w') as z:
    z.writestr('engine/__init__.py', '')
    z.write(tokenize_py, 'engine/tokenize.py')
  return zip_path


def ship_code(sc, code_dir, work_dir):
  """Make build_lib, inverted_index_gcp and engine.tokenize importable on executors.

  code_dir mirrors final_project/: build/build_lib.py, inverted_index_gcp.py,
  engine/tokenize.py.
  """
  os.makedirs(work_dir, exist_ok=True)
  zip_path = make_engine_zip(os.path.join(code_dir, 'engine', 'tokenize.py'),
                             os.path.join(work_dir, 'engine_pkg.zip'))
  sc.addPyFile(zip_path)
  sc.addPyFile(os.path.join(code_dir, 'inverted_index_gcp.py'))
  sc.addPyFile(os.path.join(code_dir, 'build', 'build_lib.py'))


STEM_PROBE = ['running', 'generously', 'conditional', 'relational', 'hopefully',
              'universities', 'organization', 'dying', 'agreed', 'feudalism',
              'sensibility', 'probate', 'electrical', 'oscillators', 'stonehenge',
              'mathematics', 'radically', 'abilities', 'ponies', 'caresses']
# Their stems under nltk 3.6.3 (the VM's pinned version); 3.10.4 agrees on these
# and on all 73,503 distinct words of the A2 sample.
STEM_EXPECTED = ['run', 'gener', 'condit', 'relat', 'hope', 'univers', 'organ', 'die',
                 'agre', 'feudal', 'sensibl', 'probat', 'electr', 'oscil', 'stoneheng',
                 'mathemat', 'radic', 'abil', 'poni', 'caress']


def _env_report(_):
  import socket
  import inspect
  import numpy
  import nltk
  import engine.tokenize as tk
  import inverted_index_gcp as iig
  from google.cloud import storage
  src = inspect.getsource(iig.InvertedIndex.write_a_posting_list)
  gcs = getattr(storage, '__version__', '?') + ('' if hasattr(storage.Blob, 'open') else ' NO Blob.open')
  yield {'host': socket.gethostname(), 'python': sys.version.split()[0],
         'numpy': numpy.__version__, 'nltk': nltk.__version__, 'gcs': gcs,
         'fixed_index_module': 'min(tf, TF_MASK)' in src,
         'stems': [tk.stem(w) for w in STEM_PROBE]}


def check_environment(sc, expected_nltk=None, n=16):
  """Check driver and executors: fixed inverted_index_gcp, and Porter stems equal
  to STEM_EXPECTED everywhere. expected_nltk (optional) also pins the version."""
  driver = next(_env_report(None))
  execs = sc.parallelize(range(n), n).mapPartitions(_env_report).collect()
  print('driver  :', {k: v for k, v in driver.items() if k != 'stems'})
  seen = {}
  for e in execs:
    seen[(e['host'], e['python'], e['numpy'], e['nltk'], e['gcs'], e['fixed_index_module'])] = e['stems']
  for k in seen:
    print('executor:', k)
  problems = []
  if not driver['fixed_index_module'] or not all(e['fixed_index_module'] for e in execs):
    problems.append('an old inverted_index_gcp.py (tf masked, not capped) is being imported')
  if any('NO Blob.open' in e['gcs'] for e in execs + [driver]):
    problems.append('google-cloud-storage without Blob.open (need >= 1.38)')
  if any(e['stems'] != STEM_EXPECTED for e in execs + [driver]):
    problems.append('Porter stems differ from STEM_EXPECTED (nltk 3.6.3)')
  versions = set([driver['nltk']] + [e['nltk'] for e in execs])
  if expected_nltk and versions != set([expected_nltk]):
    problems.append('nltk versions %s, expected %s' % (sorted(versions), expected_nltk))
  if problems:
    raise RuntimeError('environment check failed: ' + '; '.join(problems))
  print('environment OK; nltk', sorted(versions))
  return driver, execs


def make_local_spark(cores=4, driver_memory='4g', tmp_dir=None):
  """A local SparkSession whose Python workers use this interpreter."""
  os.environ.setdefault('PYSPARK_PYTHON', sys.executable)
  os.environ.setdefault('PYSPARK_DRIVER_PYTHON', sys.executable)
  from pyspark.sql import SparkSession
  b = (SparkSession.builder.master('local[%d]' % cores).appName('ir-build-local')
       .config('spark.driver.memory', driver_memory)
       .config('spark.sql.shuffle.partitions', str(cores))
       .config('spark.default.parallelism', str(cores))
       .config('spark.ui.enabled', 'false'))
  if tmp_dir:
    b = b.config('spark.local.dir', tmp_dir)
  spark = b.getOrCreate()
  spark.sparkContext.setLogLevel('WARN')
  return spark


# --------------------------------------------------------------------------
# Tokenizing
# --------------------------------------------------------------------------
def count_terms(text):
  """(Counter(tokenize(text)), Counter(tokenize_stem(text))) in one regex pass.

  Same result as calling the two engine.tokenize functions (both are
  `[f(m.group()) for m in RE_WORD.finditer(text.lower()) if m.group() not in S]`),
  but runs the regex once and stems each distinct word once per text instead
  of once per occurrence. `check_count_terms` asserts the equivalence.
  """
  raw = Counter(m.group() for m in RE_WORD.finditer(text.lower()))
  plain = Counter()
  stemmed = Counter()
  for w, c in raw.items():
    if w not in ALL_STOPWORDS:
      plain[w] = c
    if w not in SEARCH_STOPWORDS:
      stemmed[stem_cached(w)] += c
  return plain, stemmed


def check_count_terms(texts):
  """Assert count_terms == (Counter(tokenize), Counter(tokenize_stem)) on texts."""
  n = 0
  for t in texts:
    t = t or ''
    p, s = count_terms(t)
    if p != Counter(tokenize(t)) or s != Counter(tokenize_stem(t)):
      raise AssertionError('count_terms differs from engine.tokenize on: %r' % t[:200])
    n += 1
  return n


CHECK_TEXTS = [
  "Stonehenge is a prehistoric monument on Salisbury Plain in Wiltshire, England.",
  "The History of the FIRST people: two-part series, one second; Running runners ran.",
  "Don't won't it's #hashtag @user e-mail co-operate x86-64 naïve café 東京 ÀÉÎ",
  "",
]


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def bucket_hash(term):
  """Deterministic int hash of a term (A3's blake2b, digest 5 bytes)."""
  return int(hashlib.blake2b(term.encode('utf8'), digest_size=5).hexdigest(), 16)


def pack_counts(cnt):
  """Counter -> (space-joined terms, uint32 tf bytes). Terms never contain spaces."""
  if not cnt:
    return '', b''
  return ' '.join(cnt.keys()), array('I', cnt.values()).tobytes()


def unpack_counts(keys, tfs):
  if not keys:
    return [], array('I')
  a = array('I')
  a.frombytes(tfs)
  return keys.split(' '), a


def read_parquet(spark, input_paths, columns):
  if isinstance(input_paths, str):
    input_paths = [input_paths]
  return spark.read.parquet(*input_paths).select(*columns)


def collect_columns(rdd, dtypes):
  """Collect an RDD of equal-length tuples into numpy columns.

  Each partition is packed into numpy arrays before it leaves the executor,
  so 6M rows travel as a few hundred MB, not as millions of Python tuples.
  """
  def pack(it):
    cols = [[] for _ in dtypes]
    for row in it:
      for c, v in zip(cols, row):
        c.append(v)
    yield [np.array(c, dtype=dt) for c, dt in zip(cols, dtypes)]
  parts = rdd.mapPartitions(pack).collect()
  return [np.concatenate([p[i] for p in parts]) if parts else np.zeros(0, dt)
          for i, dt in enumerate(dtypes)]


def align(doc_ids, ids, values, dtype, what):
  """Place values (keyed by ids) at the rows of sorted doc_ids; 0 elsewhere."""
  out = np.zeros(len(doc_ids), dtype=dtype)
  if len(ids) == 0:
    return out
  if len(np.unique(ids)) != len(ids):
    raise ValueError('%s: duplicate ids' % what)
  pos = np.searchsorted(doc_ids, ids)
  pos_c = np.minimum(pos, len(doc_ids) - 1)
  ok = doc_ids[pos_c] == ids
  out[pos_c[ok]] = values[ok]
  log('%s: %d values, %d placed, %d ids not in doc_ids (dropped), %d rows left 0'
      % (what, len(ids), ok.sum(), (~ok).sum(), len(doc_ids) - ok.sum()))
  return out


def load_doc_ids(out):
  ids = out.load_npy(DOC_TABLE + '/doc_ids.npy')
  assert ids.dtype == np.int32 and np.all(np.diff(ids) > 0)
  return ids


# --------------------------------------------------------------------------
# Posting writer
# --------------------------------------------------------------------------
def _write_bucket(bucket_id, it, base_dir, bucket_name, min_df, sum_duplicates):
  """Write one bucket of ((term, doc_id), tf) records sorted by (term, doc_id)."""
  df = {}

  def lists():
    for term, group in itertools.groupby(it, key=lambda kv: kv[0][0]):
      pl = []
      for k, tf in group:
        if pl and k[1] <= pl[-1][0]:
          if sum_duplicates and k[1] == pl[-1][0]:
            pl[-1] = (k[1], pl[-1][1] + tf)
            continue
          raise ValueError('posting list of %r: doc %d out of order or repeated' % (term, k[1]))
        pl.append((k[1], tf))
      if len(pl) >= min_df:
        df[term] = len(pl)
        yield term, pl

  gen = lists()
  first = next(gen, None)
  if first is None:
    return
  InvertedIndex.write_a_posting_list((bucket_id, itertools.chain([first], gen)),
                                     base_dir, bucket_name)
  yield bucket_id, df


def write_postings(pairs, out, name, num_buckets, min_df=1, sum_duplicates=False):
  """Write a posting index from an RDD of ((term, doc_id), tf).

  One shuffle: records go to bucket blake2b(term) % num_buckets, sorted by
  (term, doc_id) inside the bucket, and each bucket is streamed to
  `write_a_posting_list` one term at a time. Keys must be unique unless
  sum_duplicates, which adds up the tf of equal keys (adjacent after the sort).
  min_df filters on the number of distinct docs. Writes <out>/<name>/index.pkl.
  """
  t0 = time.time()
  base_dir, bucket_name = out.posting_target(name)
  out.makedirs(name)
  res = (pairs.repartitionAndSortWithinPartitions(
            num_buckets, partitionFunc=lambda k: bucket_hash(k[0]))
         .mapPartitionsWithIndex(
            lambda i, it: _write_bucket(i, it, base_dir, bucket_name, min_df, sum_duplicates))
         .collect())
  df = {}
  posting_locs = defaultdict(list)
  for bucket_id, bdf in res:
    df.update(bdf)
    locs = pickle.loads(out.read_bytes('%s/%d_posting_locs.pickle' % (name, bucket_id)))
    for w, l in locs.items():
      posting_locs[w].extend(l)
  if set(df) != set(posting_locs):
    raise RuntimeError('%s: df and posting_locs disagree' % name)
  index = InvertedIndex()
  index.df = df                      # plain dict, as in the A3 body index
  index.posting_locs = posting_locs
  index.write_index(base_dir, 'index', bucket_name)
  n_post = sum(df.values())
  log('%s: %d terms, %d postings, %d buckets written, %.0fs -> %s'
      % (name, len(df), n_post, len(res), time.time() - t0, out.url(name)))
  return {'terms': len(df), 'postings': n_post, 'buckets': len(res),
          'seconds': time.time() - t0}


def read_index(out, name):
  base_dir, bucket_name = out.posting_target(name)
  return InvertedIndex.read_index(base_dir, 'index', bucket_name)


def read_posting_list(out, name, index, w):
  base_dir, bucket_name = out.posting_target(name)
  return index.read_a_posting_list(base_dir, w, bucket_name)


# --------------------------------------------------------------------------
# Input checks
# --------------------------------------------------------------------------
def duplicate_ids(spark, input_paths):
  """Ids that occur more than once in the input (reads the id column only)."""
  from pyspark.sql import functions as F
  d = read_parquet(spark, input_paths, ['id']).groupBy('id').count().filter(F.col('count') > 1)
  return [r['id'] for r in d.collect()]


# --------------------------------------------------------------------------
# Stage: titles
# --------------------------------------------------------------------------
def _title_record(doc_id, title):
  title = title or ''
  plain, stemmed = count_terms(title)
  return (doc_id, title, plain, stemmed)


def _pack_titles(it):
  ids, lens, blens, blobs = [], [], [], []
  for doc_id, title, plain, _ in it:
    b = title.encode('utf-8')
    ids.append(doc_id)
    lens.append(sum(plain.values()))
    blens.append(len(b))
    blobs.append(b)
  yield (np.array(ids, np.int64), np.array(lens, np.int32),
         np.array(blens, np.int64), b''.join(blobs))


def stage_titles(spark, input_paths, out, num_buckets=64):
  """doc_ids, titles.bin, title_offsets, title_len; title/ and title_stem/."""
  from pyspark import StorageLevel
  t0 = time.time()
  recs = (read_parquet(spark, input_paths, ['id', 'title']).rdd
          .map(lambda r: _title_record(r[0], r[1]))
          .persist(StorageLevel.MEMORY_AND_DISK))
  parts = recs.mapPartitions(_pack_titles).collect()
  ids = np.concatenate([p[0] for p in parts])
  lens = np.concatenate([p[1] for p in parts])
  blens = np.concatenate([p[2] for p in parts])
  blob = b''.join(p[3] for p in parts)
  starts = np.zeros(len(blens), np.int64)
  np.cumsum(blens[:-1], out=starts[1:])
  if len(np.unique(ids)) != len(ids):
    raise ValueError('duplicate article ids in the input; see duplicate_ids()')
  if ids.min() < 0 or ids.max() >= 2**31:
    raise ValueError('article id outside int32')
  order = np.argsort(ids, kind='stable')
  doc_ids = ids[order].astype(np.int32)
  mv = memoryview(blob)
  titles_bin = b''.join(mv[s:s + n] for s, n in zip(starts[order].tolist(), blens[order].tolist()))
  offsets = np.zeros(len(doc_ids) + 1, np.int64)
  np.cumsum(blens[order], out=offsets[1:])
  out.save_npy(DOC_TABLE + '/doc_ids.npy', doc_ids)
  out.write_bytes(DOC_TABLE + '/titles.bin', titles_bin)
  log('saved %s  %.1f MB' % (out.url(DOC_TABLE + '/titles.bin'), len(titles_bin) / 2**20))
  out.save_npy(DOC_TABLE + '/title_offsets.npy', offsets)
  out.save_npy(DOC_TABLE + '/title_len.npy', lens[order].astype(np.int32))
  log('titles: N=%d, doc table part %.0fs' % (len(doc_ids), time.time() - t0))
  stats = {'N': len(doc_ids)}
  stats['title'] = write_postings(
      recs.flatMap(lambda r: (((t, r[0]), tf) for t, tf in r[2].items())),
      out, 'title', num_buckets)
  stats['title_stem'] = write_postings(
      recs.flatMap(lambda r: (((t, r[0]), tf) for t, tf in r[3].items())),
      out, 'title_stem', num_buckets)
  recs.unpersist()
  return stats


# --------------------------------------------------------------------------
# Stage: anchor
# --------------------------------------------------------------------------
def anchor_texts(spark, input_paths):
  """DataFrame (tgt, text, n): n = number of source pages linking to article
  `tgt` with exactly this anchor text.

  Done in Spark SQL (the JVM), since the corpus has ~240M links: a page's
  repeated (target, text) links count once, self-links and empty texts are
  dropped, and only targets that are articles of the corpus are kept.
  """
  from pyspark.sql import functions as F
  links = (read_parquet(spark, input_paths, ['id', 'anchor_text'])
           .select(F.col('id').alias('src'), F.explode('anchor_text').alias('l'))
           .select('src', F.col('l.id').alias('tgt'), F.col('l.text').alias('text'))
           .filter((F.col('tgt') != F.col('src')) & F.col('text').isNotNull()
                   & (F.col('text') != ''))
           .distinct())
  articles = read_parquet(spark, input_paths, ['id']).withColumnRenamed('id', 'tgt')
  return links.join(articles, 'tgt', 'left_semi').groupBy('tgt', 'text').agg(F.count('*').alias('n'))


def _anchor_pairs(r, which):
  """((term, tgt), n * tf) for one (tgt, text, n) row; which: 0 plain, 1 stem."""
  tgt, text, n = r[0], r[1], r[2]
  return (((t, tgt), n * tf) for t, tf in count_terms(text)[which].items())


def stage_anchor(spark, input_paths, out, num_buckets=64, num_partitions=128):
  """anchor/, anchor_stem/ and anchor_len.npy (doc_id = link target)."""
  from pyspark import StorageLevel
  t0 = time.time()
  doc_ids = load_doc_ids(out)
  at = (anchor_texts(spark, input_paths).rdd.map(lambda r: (r[0], r[1], r[2]))
        .persist(StorageLevel.MEMORY_AND_DISK))
  lens = (at.map(lambda r: (r[0], r[2] * len(tokenize(r[1]))))
          .reduceByKey(add, num_partitions))
  ids, vals = collect_columns(lens, [np.int64, np.int64])
  if len(vals) and vals.max() >= 2**31:
    raise ValueError('anchor_len overflows int32')
  out.save_npy(DOC_TABLE + '/anchor_len.npy',
               align(doc_ids, ids, vals, np.int32, 'anchor_len'))
  log('anchor: %d targets, %.0fs' % (len(ids), time.time() - t0))
  stats = {'targets': len(ids)}
  stats['anchor'] = write_postings(at.flatMap(lambda r: _anchor_pairs(r, 0)), out, 'anchor',
                                   num_buckets, sum_duplicates=True)
  stats['anchor_stem'] = write_postings(at.flatMap(lambda r: _anchor_pairs(r, 1)), out,
                                        'anchor_stem', num_buckets, sum_duplicates=True)
  at.unpersist()
  return stats


# --------------------------------------------------------------------------
# Body: one tokenizing pass, persisted for the three body stages
# --------------------------------------------------------------------------
def pack_blob(cnt):
  """Counter -> zlib(uint32 len(terms) + utf-8 space-joined terms + uint32 tfs).

  Compressed because the body records are persisted to the workers' disks
  and read by several passes (about 3x smaller than the raw strings)."""
  keys, tfs = pack_counts(cnt)
  kb = keys.encode('utf-8')
  return zlib.compress(struct.pack('<I', len(kb)) + kb + tfs, 1)


def unpack_blob(blob):
  """-> (list of terms, array('I') of tfs)."""
  d = zlib.decompress(blob)
  n = struct.unpack_from('<I', d)[0]
  return unpack_counts(d[4:4 + n].decode('utf-8'), d[4 + n:])


def _body_record(doc_id, text):
  plain, stemmed = count_terms(text or '')
  return (doc_id, sum(plain.values()), sum(stemmed.values()), pack_blob(plain), pack_blob(stemmed))


def body_counts(spark, input_paths):
  """RDD of (doc_id, body_len, body_stem_len, plain_blob, stem_blob).

  Persist it (DISK_ONLY on the cluster): the regex and the stemmer are the
  expensive part, and body_stats, body_stem and body_norm all read it.
  """
  return (read_parquet(spark, input_paths, ['id', 'text']).rdd
          .map(lambda r: _body_record(r[0], r[1])))


def stage_body_stats(counts, out):
  t0 = time.time()
  doc_ids = load_doc_ids(out)
  ids, bl, bsl = collect_columns(counts.map(lambda r: (r[0], r[1], r[2])),
                                 [np.int64, np.int64, np.int64])
  if len(ids) != len(doc_ids):
    raise ValueError('body has %d docs, doc_ids %d' % (len(ids), len(doc_ids)))
  if bl.max() >= 2**31 or bsl.max() >= 2**31:
    raise ValueError('body length overflows int32')
  out.save_npy(DOC_TABLE + '/body_len.npy', align(doc_ids, ids, bl, np.int32, 'body_len'))
  out.save_npy(DOC_TABLE + '/body_stem_len.npy',
               align(doc_ids, ids, bsl, np.int32, 'body_stem_len'))
  log('body_stats: %.0fs; total body tokens %d, stem tokens %d'
      % (time.time() - t0, bl.sum(), bsl.sum()))
  return {'docs': len(ids), 'tokens': int(bl.sum()), 'stem_tokens': int(bsl.sum())}


def _stem_pairs(r):
  terms, tfs = unpack_blob(r[4])
  d = r[0]
  return (((t, d), tf) for t, tf in zip(terms, tfs))


def stage_body_stem(counts, out, num_buckets=256, min_df=3):
  return write_postings(counts.flatMap(_stem_pairs), out, 'body_stem', num_buckets, min_df)


def _plain_pairs(r):
  terms, tfs = unpack_blob(r[3])
  d = r[0]
  return (((t, d), tf) for t, tf in zip(terms, tfs))


def stage_body_full(counts, out, num_buckets=256, min_df=3):
  """Unstemmed body index with the same df cutoff as body_stem (df >= 3), for
  search_body. It replaces the A3 index (df > 50), which dropped rare words."""
  return write_postings(counts.flatMap(_plain_pairs), out, 'body_full', num_buckets, min_df)


def _idf2(df, n):
  x = math.log10(n / df)
  return x * x


_DOC_KEY = '\x00doc'   # never a term (RE_WORD matches no \x00)


def _norm_records(r, w2_bc):
  """One pass over a body record for body_norm.

  Terms in the broadcast dict are summed here into one record
  ((_DOC_KEY, doc), (doc, sum)); every other term yields (term, (doc, tf)),
  to be joined with its idf^2.
  """
  w2 = w2_bc.value
  terms, tfs = unpack_blob(r[3])
  d = r[0]
  s = 0.0
  for t, tf in zip(terms, tfs):
    x = w2.get(t)
    if x is None:
      yield t, (d, tf)
    else:
      s += tf * tf * x
  yield (_DOC_KEY, d), (d, s)


def _norm_value(kv):
  """After leftOuterJoin: (doc, contribution to the squared norm)."""
  key, ((d, v), w) = kv
  if w is None:
    if isinstance(key, tuple) and key[0] == _DOC_KEY:
      return d, v                      # the per-doc sum over broadcast terms
    raise ValueError('term %r has no df' % (key,))
  return d, v * v * w                  # rare term: tf^2 * idf^2


def stage_body_norm(spark, counts, out, num_partitions=256, broadcast_min_df=50):
  """body_norm[d] = sqrt(sum_t (tf * log10(N/df_t))^2) over all `tokenize` terms.

  df counts every article (no filter). The vocabulary is ~10M+ terms, so it is
  never broadcast whole: terms with df > broadcast_min_df (~0.5M on the full
  corpus) go out as a broadcast dict and are summed map-side; the rare terms
  (df <= broadcast_min_df, few postings each) are joined by term. Two passes
  over the body records: df, then norms.
  """
  from pyspark import StorageLevel
  sc = spark.sparkContext
  t0 = time.time()
  doc_ids = load_doc_ids(out)
  N = len(doc_ids)
  df = (counts.flatMap(lambda r: ((t, 1) for t in unpack_blob(r[3])[0]))
        .reduceByKey(add, num_partitions)
        .persist(StorageLevel.MEMORY_AND_DISK))
  frequent = (df.filter(lambda kv: kv[1] > broadcast_min_df)
              .map(lambda kv: (kv[0], _idf2(kv[1], N))).collectAsMap())
  n_terms = df.count()
  log('body_norm: vocabulary %d terms, %d with df > %d broadcast (%.0fs)'
      % (n_terms, len(frequent), broadcast_min_df, time.time() - t0))
  w2_bc = sc.broadcast(frequent)
  rare = (df.filter(lambda kv: kv[1] <= broadcast_min_df)
          .map(lambda kv: (kv[0], _idf2(kv[1], N))))
  totals = (counts.flatMap(lambda r: _norm_records(r, w2_bc))
            .leftOuterJoin(rare, num_partitions)
            .map(_norm_value)
            .reduceByKey(add, num_partitions))
  ids, sq = collect_columns(totals, [np.int64, np.float64])
  if len(ids) != N:
    raise ValueError('body_norm has %d docs, doc_ids %d' % (len(ids), N))
  norm = np.sqrt(sq)
  out.save_npy(DOC_TABLE + '/body_norm.npy', align(doc_ids, ids, norm, np.float32, 'body_norm'))
  df.unpersist()
  w2_bc.unpersist()
  log('body_norm: %.0fs' % (time.time() - t0))
  return {'vocab': n_terms, 'broadcast_terms': len(frequent), 'seconds': time.time() - t0}


# --------------------------------------------------------------------------
# Stage: pagerank
# --------------------------------------------------------------------------
def stage_pagerank(spark, csv_path, out):
  doc_ids = load_doc_ids(out)
  rows = spark.read.csv(csv_path, schema='id LONG, pagerank DOUBLE', header=False).rdd
  ids, pr = collect_columns(rows.map(lambda r: (r[0], r[1])), [np.int64, np.float64])
  log('pagerank: %d rows read' % len(ids))
  out.save_npy(DOC_TABLE + '/pagerank.npy', align(doc_ids, ids, pr, np.float32, 'pagerank'))
  return {'rows': len(ids)}


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------
DOC_ARRAYS = {'doc_ids': np.int32, 'body_len': np.int32, 'body_norm': np.float32,
              'body_stem_len': np.int32, 'title_len': np.int32, 'anchor_len': np.int32,
              'pagerank': np.float32}


def title_of(doc_ids, offsets, titles_bin, doc_id):
  i = int(np.searchsorted(doc_ids, doc_id))
  if i >= len(doc_ids) or doc_ids[i] != doc_id:
    return None
  return titles_bin[offsets[i]:offsets[i + 1]].decode('utf-8')


def validate(out, spot_ids=(), spot_terms=(), names=POSTING_NAMES):
  """Check the doc_table arrays and posting indexes; print spot checks. Returns problems."""
  problems = []
  dt = {}
  for name, dtype in DOC_ARRAYS.items():
    rel = '%s/%s.npy' % (DOC_TABLE, name)
    if not out.exists(rel):
      problems.append('missing ' + rel)
      continue
    dt[name] = out.load_npy(rel)
    if dt[name].dtype != dtype:
      problems.append('%s dtype %s, want %s' % (rel, dt[name].dtype, np.dtype(dtype)))
  if 'doc_ids' not in dt:
    print('PROBLEMS:', problems)
    return problems
  ids = dt['doc_ids']
  N = len(ids)
  if not np.all(np.diff(ids) > 0):
    problems.append('doc_ids not strictly ascending')
  for name, a in dt.items():
    if len(a) != N:
      problems.append('%s has %d rows, N=%d' % (name, len(a), N))
  offsets = out.load_npy(DOC_TABLE + '/title_offsets.npy')
  titles_bin = out.read_bytes(DOC_TABLE + '/titles.bin')
  if offsets.dtype != np.int64 or len(offsets) != N + 1 or offsets[-1] != len(titles_bin) \
     or offsets[0] != 0 or np.any(np.diff(offsets) < 0):
    problems.append('title_offsets inconsistent with titles.bin')
  else:
    try:
      titles_bin.decode('utf-8')
    except UnicodeDecodeError as e:
      problems.append('titles.bin is not utf-8: %s' % e)
  print('N = %d articles' % N)
  for name, a in dt.items():
    if name == 'doc_ids':
      continue
    print('  %-14s zeros %9d  min %-12.6g max %-12.6g mean %.6g'
          % (name, int((a == 0).sum()), a.min(), a.max(), a.astype(np.float64).mean()))
  for d in spot_ids:
    i = int(np.searchsorted(ids, d))
    if i >= N or ids[i] != d:
      problems.append('spot id %d not in doc_ids' % d)
      continue
    print('doc %d %r: %s' % (d, title_of(ids, offsets, titles_bin, d),
                             {k: float(v[i]) for k, v in dt.items() if k != 'doc_ids'}))
  for name in names:
    if not out.exists(name + '/index.pkl'):
      problems.append('missing %s/index.pkl' % name)
      continue
    idx = read_index(out, name)
    n_post = sum(idx.df.values())
    bad_locs = [w for w, l in itertools.islice(idx.posting_locs.items(), 1000)
                if any('/' in f for f, _ in l)]
    if bad_locs:
      problems.append('%s: posting locations are not bare file names' % name)
    if set(idx.df) != set(idx.posting_locs):
      problems.append('%s: df and posting_locs keys differ' % name)
    print('%-12s %9d terms %12d postings' % (name, len(idx.df), n_post))
    for t in spot_terms:
      tt = t if not name.endswith('_stem') else stem(t)
      pl = read_posting_list(out, name, idx, tt)
      docs = [p[0] for p in pl]
      if docs != sorted(set(docs)):
        problems.append('%s/%s: posting list not sorted/unique' % (name, tt))
      if len(pl) != idx.df.get(tt, 0):
        problems.append('%s/%s: %d postings read, df %d' % (name, tt, len(pl), idx.df.get(tt, 0)))
      hits = {d: tf for d, tf in pl if d in set(spot_ids)}
      print('   %-12s df %-7d spot ids %s  top tf %s' % (
          tt, len(pl), hits, sorted(pl, key=lambda p: -p[1])[:3]))
  print('PROBLEMS:' if problems else 'validation OK', problems if problems else '')
  return problems


def run_gsutil(args):
  """Run gsutil and print its output (cluster only)."""
  r = subprocess.run(['gsutil'] + list(args), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                     universal_newlines=True)
  print(r.stdout)
  if r.returncode != 0:
    raise RuntimeError('gsutil %s failed' % ' '.join(args))
  return r.stdout
