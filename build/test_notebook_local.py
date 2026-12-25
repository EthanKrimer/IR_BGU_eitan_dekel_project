"""Execute build_indexes.ipynb locally on the sample and compare with run_local.py's output.

  .venv/bin/python final_project/build/run_local.py      # first: builds data/sample/ and its inputs
  .venv/bin/python final_project/build/test_notebook_local.py

Replaces the notebook's parameters cell with local values (no GCS, local
Spark, python3 kernel), runs it with nbconvert, writes the executed copy to
data/sample/_build/nb_executed.ipynb, and checks that every output file the
notebook wrote equals the one run_local.py wrote (posting lists compared after
decoding, since bucket file names follow the bucket count).
"""
import os
import shutil
import sys

import nbformat
import numpy as np
from nbconvert.preprocessors import ExecutePreprocessor

HERE = os.path.dirname(os.path.abspath(__file__))
FINAL = os.path.dirname(HERE)
sys.path[:0] = [HERE, FINAL]
import build_lib as bl  # noqa: E402
from run_local import JBR  # noqa: E402

SAMPLE = os.path.join(FINAL, 'data', 'sample')
BUILD = os.path.join(SAMPLE, '_build')
NB_OUT = os.path.join(BUILD, 'nb_out')

PARAMS = '''
INPUT_GLOB = %r
OUT_ROOT = %r
BUCKET_NAME = ''
PAGERANK_CSV = %r
CODE_GCS = ''
CODE_DIR = %r
WORK_DIR = %r
RUN_TITLES = RUN_ANCHOR = RUN_BODY_STATS = RUN_BODY_STEM = RUN_BODY_FULL = RUN_BODY_NORM = RUN_PAGERANK = RUN_VALIDATE = True
NUM_BUCKETS_TITLE = 5
NUM_BUCKETS_ANCHOR = 5
NUM_BUCKETS_BODY_STEM = 7
NUM_BUCKETS_BODY_FULL = 6
NUM_PARTITIONS = 3
NORM_BROADCAST_MIN_DF = 20
BODY_PERSIST = 'MEMORY_AND_DISK'
EXPECTED_NLTK = ''
EXPECTED_N = 2000
SPOT_ID = 17341617
SPOT_TITLE = 'Phouvong District'
SPOT_TERM = 'phouvong'
LOCAL_CORES = 3
''' % (os.path.join(BUILD, 'input', 'multistream*.parquet'), NB_OUT,
       os.path.join(BUILD, 'pr', 'part-*.csv.gz'), FINAL, os.path.join(BUILD, 'nb_work'))


def run_notebook(params, executed_name):
  nb = nbformat.read(os.path.join(HERE, 'build_indexes.ipynb'), as_version=4)
  pcell = [c for c in nb.cells if 'parameters' in c.metadata.get('tags', [])]
  assert len(pcell) == 1
  pcell[0].source = params
  ep = ExecutePreprocessor(timeout=1200, kernel_name='python3')
  try:
    ep.preprocess(nb, {'metadata': {'path': BUILD}})
  finally:
    nbformat.write(nb, os.path.join(BUILD, executed_name))
  print('notebook executed:', os.path.join(BUILD, executed_name))
  return nb


def main():
  os.environ.setdefault('JAVA_HOME', JBR)
  os.environ['PYSPARK_PYTHON'] = sys.executable
  shutil.rmtree(NB_OUT, ignore_errors=True)
  # resume test: a first run that stops after the anchor stage, then a second
  # run with only the remaining stages on the same output root
  first = PARAMS.replace('RUN_TITLES = RUN_ANCHOR = RUN_BODY_STATS = RUN_BODY_STEM = RUN_BODY_FULL = RUN_BODY_NORM = RUN_PAGERANK = RUN_VALIDATE = True',
                         'RUN_TITLES = RUN_ANCHOR = True\nRUN_BODY_STATS = RUN_BODY_STEM = RUN_BODY_FULL = RUN_BODY_NORM = RUN_PAGERANK = RUN_VALIDATE = False')
  assert first != PARAMS
  run_notebook(first, 'nb_executed_part1.ipynb')
  second = PARAMS.replace('RUN_TITLES = RUN_ANCHOR = RUN_BODY_STATS', 'RUN_TITLES = RUN_ANCHOR = False\nRUN_BODY_STATS')
  assert second != PARAMS
  nb = run_notebook(second, 'nb_executed.ipynb')
  for c in nb.cells:
    if c.cell_type == 'code':
      for o in c.get('outputs', []):
        if o.get('name') == 'stdout' and ('validation' in o['text'] or 'title of' in o['text']):
          print(''.join(l for l in o['text'].splitlines(True) if 'WARN' not in l)[-1500:])

  a, b = bl.Out(SAMPLE), bl.Out(NB_OUT)
  bad = []
  for name in bl.DOC_ARRAYS:
    if not np.array_equal(a.load_npy('doc_table/%s.npy' % name), b.load_npy('doc_table/%s.npy' % name)):
      if name == 'body_norm' and np.allclose(a.load_npy('doc_table/body_norm.npy'),
                                             b.load_npy('doc_table/body_norm.npy'), rtol=1e-6):
        continue   # summation order differs with the partitioning
      bad.append(name)
  for f in ('doc_table/titles.bin', 'doc_table/title_offsets.npy'):
    if a.read_bytes(f) != b.read_bytes(f):
      bad.append(f)
  for name in bl.POSTING_NAMES:
    ia, ib = bl.read_index(a, name), bl.read_index(b, name)
    if ia.df != ib.df:
      bad.append(name + ' df')
      continue
    diff = sum(bl.read_posting_list(a, name, ia, w) != bl.read_posting_list(b, name, ib, w)
               for w in ia.df)
    if diff:
      bad.append('%s: %d lists' % (name, diff))
  print('notebook output == run_local output' if not bad else 'DIFFERENCES: %s' % bad)
  sys.exit(1 if bad else 0)


if __name__ == '__main__':
  main()
