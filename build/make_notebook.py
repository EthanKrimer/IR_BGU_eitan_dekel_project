"""Generates build_indexes.ipynb (edit here, then run: .venv/bin/python final_project/build/make_notebook.py)."""
import os
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

cells = []
md = lambda s: cells.append(new_markdown_cell(s.strip('\n')))


def code(s, tags=None):
  c = new_code_cell(s.strip('\n'))
  if tags:
    c.metadata['tags'] = tags
  cells.append(c)


md('''
# Final project: build the indexes and per-article tables (B3)

Builds everything in PLAN.md "Data formats" except `body/` (copied from the A3
index `postings_gcp/`) and `pv/`: the posting indexes `title/`, `title_stem/`,
`anchor/`, `anchor_stem/`, `body_stem/` and the arrays in `doc_table/`.
All logic lives in `build_lib.py` (tested locally on the A2 sample by
`run_local.py` / `test_sample.py`); this notebook only sets parameters and calls it.

Run unattended on the Dataproc master (see `README_build.md`):
`sudo bash run_notebook_on_master.sh build_indexes.ipynb`.
To resume after a failure, set the finished stages' `RUN_*` flags to False,
re-upload the notebook and run it again. Every stage writes its own outputs.
''')

code('''
# Parameters (papermill)
INPUT_GLOB = 'gs://ir-course-6503-data/multistream*.parquet'  # never list the bucket root
OUT_ROOT = 'gs://ir-course-6503-data/final/'
BUCKET_NAME = 'ir-course-6503-data'
PAGERANK_CSV = 'gs://ir-course-6503-data/pr/part-*.csv.gz'     # id,pagerank; no header
CODE_GCS = 'gs://ir-course-6503-notebooks/jupyter/final_build'  # mirrors final_project/ ('' = use CODE_DIR as is)
CODE_DIR = '/home/dataproc/final_build'
WORK_DIR = '/home/dataproc/final_build_work'

RUN_TITLES = True       # doc_ids, titles.bin, title_offsets, title_len; title/, title_stem/
RUN_ANCHOR = True       # anchor/, anchor_stem/, anchor_len
RUN_BODY_STATS = True   # body_len, body_stem_len
RUN_BODY_STEM = True    # body_stem/ (df >= 3)
RUN_BODY_FULL = True    # body_full/ (unstemmed, df >= 3): replaces the A3 body/ (df > 50)
RUN_BODY_NORM = True    # body_norm
RUN_PAGERANK = True     # pagerank
RUN_VALIDATE = True

NUM_BUCKETS_TITLE = 64
NUM_BUCKETS_ANCHOR = 64
NUM_BUCKETS_BODY_STEM = 256
NUM_BUCKETS_BODY_FULL = 256
NUM_PARTITIONS = 256          # reduceByKey / join partitions
NORM_BROADCAST_MIN_DF = 50    # body_norm: terms with df above this are broadcast, the rest joined
BODY_PERSIST = 'DISK_ONLY'    # body records shared by the 3 body stages: DISK_ONLY, MEMORY_AND_DISK or NONE (recompute)
EXPECTED_NLTK = ''            # e.g. '3.6.3' to require that exact version; stems are checked anyway
EXPECTED_N = 6348910          # 0 to skip the count check

SPOT_ID = 27633               # Stonehenge
SPOT_TITLE = 'Stonehenge'
SPOT_TERM = 'stonehenge'
LOCAL_CORES = 4               # only used when no `spark` session exists (local test)
''', tags=['parameters'])

md('## Setup: fetch the code, ship it to the executors')
code('''
import os, sys, time, json, subprocess
T0 = time.time()
TIMES = {}
if CODE_GCS:
    os.makedirs(CODE_DIR, exist_ok=True)
    subprocess.run(['gsutil', '-m', '-q', 'rsync', '-r', CODE_GCS.rstrip('/'), CODE_DIR], check=True)
    init = os.path.join(CODE_DIR, 'engine', '__init__.py')
    if not os.path.exists(init):
        open(init, 'w').close()
for p in (CODE_DIR, os.path.join(CODE_DIR, 'build')):
    if p not in sys.path:
        sys.path.insert(0, p)
import build_lib as bl
import inverted_index_gcp
# the A3 runner drops the old staff inverted_index_gcp.py in the cwd; make sure ours is used
assert os.path.abspath(inverted_index_gcp.__file__).startswith(os.path.abspath(CODE_DIR)), inverted_index_gcp.__file__
print('build_lib from', bl.__file__)
print('inverted_index_gcp from', inverted_index_gcp.__file__, 'PROJECT_ID', inverted_index_gcp.PROJECT_ID)

try:
    spark
except NameError:            # local test run (no pyspark kernel)
    spark = bl.make_local_spark(LOCAL_CORES)
sc = spark.sparkContext
bl.ship_code(sc, CODE_DIR, WORK_DIR)
print('spark', spark.version, 'python', sys.version.split()[0])
for k in ('spark.driver.memory', 'spark.driver.maxResultSize', 'spark.executor.memory',
          'spark.executor.cores', 'spark.executor.instances', 'spark.dynamicAllocation.enabled',
          'spark.python.worker.memory', 'spark.default.parallelism', 'spark.executor.memoryOverhead'):
    print('  %-36s %s' % (k, sc.getConf().get(k, '(default)')))
''')

code('''
# executors import the shipped modules, use the fixed index writer, and stem like nltk 3.6.3
bl.check_environment(sc, EXPECTED_NLTK or None, n=32)
out = bl.Out(OUT_ROOT)
assert out.local or out.bucket_name == BUCKET_NAME, (out.bucket_name, BUCKET_NAME)
print('output root:', out.url())
''')

md('## Input checks')
code('''
t = time.time()
sample = bl.read_parquet(spark, INPUT_GLOB, ['title', 'text']).limit(300).collect()
n_checked = bl.check_count_terms(bl.CHECK_TEXTS + [r[0] for r in sample] + [r[1] for r in sample])
print('count_terms == (tokenize, tokenize_stem) on', n_checked, 'texts')
n_docs = bl.read_parquet(spark, INPUT_GLOB, ['id']).count()
dups = bl.duplicate_ids(spark, INPUT_GLOB)
print('articles:', n_docs, ' duplicate ids:', len(dups), dups[:20])
assert not dups, 'duplicate ids: decide which copy to keep before building'
assert not EXPECTED_N or n_docs == EXPECTED_N, (n_docs, EXPECTED_N)
TIMES['input_checks'] = time.time() - t
''')

md('## Stage: titles (`doc_ids`, `titles.bin`, `title_offsets`, `title_len`; `title/`, `title_stem/`)')
code('''
if RUN_TITLES:
    t = time.time()
    print(bl.stage_titles(spark, INPUT_GLOB, out, num_buckets=NUM_BUCKETS_TITLE))
    TIMES['titles'] = time.time() - t
''')

md('## Stage: anchor (`anchor/`, `anchor_stem/`, `anchor_len`)')
code('''
if RUN_ANCHOR:
    t = time.time()
    print(bl.stage_anchor(spark, INPUT_GLOB, out, num_buckets=NUM_BUCKETS_ANCHOR,
                          num_partitions=NUM_PARTITIONS))
    TIMES['anchor'] = time.time() - t
''')

md('''
## Body stages
One tokenizing pass over the body (regex once, Porter stem once per distinct
word per article), persisted (zlib-compressed) to the workers' local disks and
read by the three body stages: body_stats 1 pass, body_stem 1, body_norm 2.
''')
code('''
from pyspark import StorageLevel
counts = None
if RUN_BODY_STATS or RUN_BODY_STEM or RUN_BODY_FULL or RUN_BODY_NORM:
    counts = bl.body_counts(spark, INPUT_GLOB)
    if BODY_PERSIST != 'NONE':
        counts = counts.persist(getattr(StorageLevel, BODY_PERSIST))
''')
code('''
if RUN_BODY_STATS:
    t = time.time()
    print(bl.stage_body_stats(counts, out))   # also materializes the persisted counts
    TIMES['body_stats'] = time.time() - t
''')
code('''
if RUN_BODY_STEM:
    t = time.time()
    print(bl.stage_body_stem(counts, out, num_buckets=NUM_BUCKETS_BODY_STEM, min_df=3))
    TIMES['body_stem'] = time.time() - t
''')
code('''
if RUN_BODY_FULL:
    t = time.time()
    print(bl.stage_body_full(counts, out, num_buckets=NUM_BUCKETS_BODY_FULL, min_df=3))
    TIMES['body_full'] = time.time() - t
''')
code('''
if RUN_BODY_NORM:
    t = time.time()
    print(bl.stage_body_norm(spark, counts, out, num_partitions=NUM_PARTITIONS,
                             broadcast_min_df=NORM_BROADCAST_MIN_DF))
    TIMES['body_norm'] = time.time() - t
if counts is not None:
    counts.unpersist()
''')

md('## Stage: pagerank')
code('''
if RUN_PAGERANK:
    t = time.time()
    print(bl.stage_pagerank(spark, PAGERANK_CSV, out))
    TIMES['pagerank'] = time.time() - t
''')

md('## Validation and sizes')
code('''
if RUN_VALIDATE:
    problems = bl.validate(out, spot_ids=[SPOT_ID], spot_terms=[SPOT_TERM])
    ids = out.load_npy('doc_table/doc_ids.npy')
    offsets = out.load_npy('doc_table/title_offsets.npy')
    title = bl.title_of(ids, offsets, out.read_bytes('doc_table/titles.bin'), SPOT_ID)
    print('title of', SPOT_ID, '=', repr(title))
    assert title == SPOT_TITLE, title
    for name in ('title', 'anchor', 'title_stem', 'anchor_stem', 'body_stem', 'body_full'):
        idx = bl.read_index(out, name)
        term = bl.stem(SPOT_TERM) if name.endswith('_stem') else SPOT_TERM
        pl = dict(bl.read_posting_list(out, name, idx, term))
        print('%-12s %r df=%d, tf for %d: %s' % (name, term, idx.df.get(term, 0), SPOT_ID, pl.get(SPOT_ID)))
        assert SPOT_ID in pl, (name, term)
    assert not problems, problems
''')
code('''
bl.size_report(out)
if not out.local:
    bl.run_gsutil(['du', '-sch', out.url().rstrip('/') + '/*'])
TIMES['total'] = time.time() - T0
print(json.dumps({k: round(v) for k, v in TIMES.items()}, indent=1))
''')

nb = new_notebook(cells=cells)
nb.metadata['kernelspec'] = {'display_name': 'PySpark', 'language': 'python', 'name': 'pyspark'}
nb.metadata['language_info'] = {'name': 'python'}
here = os.path.dirname(os.path.abspath(__file__))
nbformat.write(nb, os.path.join(here, 'build_indexes.ipynb'))
print('written build_indexes.ipynb,', len(cells), 'cells')

# build_body_full.ipynb: the same notebook running only the body_full stage and
# the validation (the 2026-12-24 search_body fix; every other output exists).
import copy, re
nb2 = copy.deepcopy(nb)
pc = [c for c in nb2.cells if 'parameters' in c.metadata.get('tags', [])]
assert len(pc) == 1
src = pc[0].source
for flag in ('RUN_TITLES', 'RUN_ANCHOR', 'RUN_BODY_STATS', 'RUN_BODY_STEM', 'RUN_BODY_NORM', 'RUN_PAGERANK'):
  src, n = re.subn(r'^%s = True' % flag, '%s = False' % flag, src, flags=re.M)
  assert n == 1, flag
pc[0].source = src
nbformat.write(nb2, os.path.join(here, 'build_body_full.ipynb'))
print('written build_body_full.ipynb')
