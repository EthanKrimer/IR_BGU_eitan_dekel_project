"""Run the build pipeline with local Spark on the 2,000-article A2 sample.

  .venv/bin/python final_project/build/run_local.py [--cores 4] [--out DIR]

Inputs are written to <out>/_build/ (created from assignment2/part15_preprocessed.pkl):
  input/multistream_sample{1,2}_preprocessed.parquet   same schema as the corpus parquet
  pr/part-00000.csv.gz                                 FAKE PageRank values (id,pagerank, no header)
Outputs go to <out>/ in the PLAN.md layout (default final_project/data/sample/).
"""
import argparse
import gzip
import os
import pickle
import random
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FINAL = os.path.dirname(HERE)
REPO = os.path.dirname(FINAL)
sys.path[:0] = [HERE, FINAL]

import build_lib as bl  # noqa: E402

SAMPLE_PKL = os.path.join(REPO, 'assignment2', 'part15_preprocessed.pkl')
JBR = os.path.expanduser('~/Library/Java/JavaVirtualMachines/jbr-21.0.11/Contents/Home')


def load_sample():
  with open(SAMPLE_PKL, 'rb') as f:
    return pickle.load(f)


def write_sample_parquet(pages, input_dir):
  """Write the sample with the corpus schema: id int64, title, text,
  anchor_text list<struct<id int64, text string>>; split in two files."""
  import pyarrow as pa
  import pyarrow.parquet as pq
  schema = pa.schema([
    ('id', pa.int64()), ('title', pa.string()), ('text', pa.string()),
    ('anchor_text', pa.list_(pa.struct([('id', pa.int64()), ('text', pa.string())]))),
  ])
  os.makedirs(input_dir, exist_ok=True)
  half = len(pages) // 2
  for i, chunk in enumerate([pages[:half], pages[half:]], 1):
    table = pa.Table.from_pydict({
      'id': [p[0] for p in chunk],
      'title': [p[1] for p in chunk],
      'text': [p[2] for p in chunk],
      'anchor_text': [[{'id': t, 'text': a} for t, a in p[3]] for p in chunk],
    }, schema=schema)
    pq.write_table(table, os.path.join(input_dir, 'multistream_sample%d_preprocessed.parquet' % i))
  return os.path.join(input_dir, 'multistream*.parquet')


def write_fake_pagerank(pages, pr_dir, seed=0):
  """A3-format CSV (id,pagerank; no header; gzip). Values are FAKE: random, for
  90% of the sample ids, plus 50 ids that are not in the sample."""
  rnd = random.Random(seed)
  os.makedirs(pr_dir, exist_ok=True)
  rows = [(p[0], rnd.lognormvariate(0, 1.5)) for p in pages if rnd.random() < 0.9]
  rows += [(10**8 + i, 1.0) for i in range(50)]
  rows.sort(key=lambda r: -r[1])
  path = os.path.join(pr_dir, 'part-00000.csv.gz')
  with gzip.open(path, 'wt') as f:
    for i, v in rows:
      f.write('%d,%r\n' % (i, v))
  return os.path.join(pr_dir, 'part-*.csv.gz')


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--cores', type=int, default=4)
  ap.add_argument('--out', default=os.path.join(FINAL, 'data', 'sample'))
  ap.add_argument('--broadcast-min-df', type=int, default=50)
  ap.add_argument('--buckets', type=int, default=8)
  args = ap.parse_args()
  if 'JAVA_HOME' not in os.environ and os.path.isdir(JBR):
    os.environ['JAVA_HOME'] = JBR

  out_dir = os.path.abspath(args.out)
  build_dir = os.path.join(out_dir, '_build')
  for name in bl.POSTING_NAMES + (bl.DOC_TABLE,):   # clean outputs we own
    shutil.rmtree(os.path.join(out_dir, name), ignore_errors=True)
  pages = load_sample()
  input_glob = write_sample_parquet(pages, os.path.join(build_dir, 'input'))
  pr_glob = write_fake_pagerank(pages, os.path.join(build_dir, 'pr'))

  spark = bl.make_local_spark(args.cores, tmp_dir=os.path.join(build_dir, 'spark_tmp'))
  sc = spark.sparkContext
  bl.ship_code(sc, FINAL, os.path.join(build_dir, 'code'))
  bl.check_environment(sc, expected_nltk=None, n=args.cores)
  print('count_terms == engine.tokenize on', bl.check_count_terms(bl.CHECK_TEXTS), 'check texts')

  out = bl.Out(out_dir)
  t0 = time.time()
  print('duplicate ids:', bl.duplicate_ids(spark, input_glob))
  stats = {}
  stats['titles'] = bl.stage_titles(spark, input_glob, out, num_buckets=args.buckets)
  stats['anchor'] = bl.stage_anchor(spark, input_glob, out, num_buckets=args.buckets,
                                    num_partitions=args.cores)
  from pyspark import StorageLevel
  counts = bl.body_counts(spark, input_glob).persist(StorageLevel.DISK_ONLY)
  stats['body_stats'] = bl.stage_body_stats(counts, out)
  stats['body_stem'] = bl.stage_body_stem(counts, out, num_buckets=args.buckets)
  stats['body_full'] = bl.stage_body_full(counts, out, num_buckets=args.buckets)
  stats['body_norm'] = bl.stage_body_norm(spark, counts, out, num_partitions=args.cores,
                                          broadcast_min_df=args.broadcast_min_df)
  counts.unpersist()
  stats['pagerank'] = bl.stage_pagerank(spark, pr_glob, out)
  print('build time %.1fs' % (time.time() - t0))
  for k, v in stats.items():
    print(k, v)
  problems = bl.validate(out, spot_ids=[pages[0][0], 17324672], spot_terms=['langnes', 'norway'])
  bl.size_report(out)
  spark.stop()
  sys.exit(1 if problems else 0)


if __name__ == '__main__':
  main()
