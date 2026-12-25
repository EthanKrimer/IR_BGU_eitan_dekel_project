"""Time each build stage locally on the A2 sample replicated K times, plus A3's body-index job.

  .venv/bin/python final_project/build/bench_scaled.py --copies 50 --cores 8 --work DIR

Copy k of article i gets id i + k*25,000 and its links point to articles of
the same copy, so the volume per article is real (all links in the corpus) but
every term's df is K times the sample's and the vocabulary stays the sample's.
The A3 job (tokenize, groupByKey, df > 50 filter, bucket groupByKey, write)
took 1903 s on the A3 cluster; timing it here too gives a local-to-cluster
factor for the estimate in README_build.md.
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
from collections import Counter
from operator import itemgetter

HERE = os.path.dirname(os.path.abspath(__file__))
FINAL = os.path.dirname(HERE)
sys.path[:0] = [HERE, FINAL]
import build_lib as bl  # noqa: E402
from run_local import load_sample, write_sample_parquet, write_fake_pagerank, JBR  # noqa: E402
from engine.tokenize import tokenize  # noqa: E402
from inverted_index_gcp import InvertedIndex  # noqa: E402


def a3_job(spark, input_glob, base_dir, num_buckets=124):
  """A3's body index, as in assignment3_gcp.ipynb (with engine.tokenize)."""
  def word_count(text, doc_id):
    return [(t, (doc_id, c)) for t, c in Counter(tokenize(text)).items()]
  rdd = bl.read_parquet(spark, input_glob, ['text', 'id']).rdd
  postings = rdd.flatMap(lambda x: word_count(x[0], x[1])).groupByKey() \
                .mapValues(lambda pl: sorted(pl, key=itemgetter(0)))
  filt = postings.filter(lambda x: len(x[1]) > 50)
  w2df = filt.mapValues(len).collectAsMap()
  os.makedirs(base_dir, exist_ok=True)
  buckets = filt.map(lambda w_pl: (bl.bucket_hash(w_pl[0]) % num_buckets, w_pl)).groupByKey(num_buckets)
  buckets.map(lambda b: InvertedIndex.write_a_posting_list(b, base_dir, None)).collect()
  return len(w2df)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--copies', type=int, default=50)
  ap.add_argument('--cores', type=int, default=8)
  ap.add_argument('--work', required=True)
  args = ap.parse_args()
  os.environ.setdefault('JAVA_HOME', JBR)
  work = os.path.abspath(args.work)
  shutil.rmtree(work, ignore_errors=True)
  pages = load_sample()
  # The sample is a 2,000-page slice, so only 0.7% of its links point inside
  # it; on the full corpus most do. Map every link target to an article of the
  # same copy (target t -> sample article t % 2000) to get the full volume.
  sample_ids = [p[0] for p in pages]
  big = []
  for k in range(args.copies):
    off = k * 25000   # the sample ids span 24,507, so copies do not collide
    big += [(i + off, t, b, [(sample_ids[tg % len(sample_ids)] + off, a) for tg, a in links])
            for i, t, b, links in pages]
  # 2 files per copy-group of 10, like many corpus files
  input_dir = os.path.join(work, 'input')
  os.makedirs(input_dir)
  import pyarrow.parquet as pq  # noqa: F401
  n_files = max(2, args.copies // 5)
  step = (len(big) + n_files - 1) // n_files
  for j in range(n_files):
    write_sample_parquet(big[j * step:(j + 1) * step], os.path.join(input_dir, 'f%02d' % j))
  input_glob = os.path.join(input_dir, 'f*', 'multistream*.parquet')
  pr_glob = write_fake_pagerank(big, os.path.join(work, 'pr'))
  chars = sum(len(p[2]) for p in big)
  n_links = sum(len(p[3]) for p in big)
  del big

  spark = bl.make_local_spark(args.cores, driver_memory='6g', tmp_dir=os.path.join(work, 'tmp'))
  sc = spark.sparkContext
  bl.ship_code(sc, FINAL, os.path.join(work, 'code'))
  out = bl.Out(os.path.join(work, 'out'))
  T = {}

  def timed(name, f):
    t = time.time()
    r = f()
    T[name] = round(time.time() - t, 1)
    print('== %s %.1fs %s' % (name, T[name], r), flush=True)

  from pyspark import StorageLevel
  timed('titles', lambda: bl.stage_titles(spark, input_glob, out, num_buckets=16))
  timed('anchor', lambda: bl.stage_anchor(spark, input_glob, out, num_buckets=16,
                                          num_partitions=args.cores * 2))
  counts = bl.body_counts(spark, input_glob).persist(StorageLevel.DISK_ONLY)
  timed('body_stats (tokenize + persist)', lambda: bl.stage_body_stats(counts, out))
  timed('body_stem', lambda: bl.stage_body_stem(counts, out, num_buckets=args.cores * 4))
  timed('body_norm', lambda: bl.stage_body_norm(spark, counts, out,
                                                num_partitions=args.cores * 4))
  counts.unpersist()
  timed('pagerank', lambda: bl.stage_pagerank(spark, pr_glob, out))
  timed('A3 body job', lambda: a3_job(spark, input_glob, os.path.join(work, 'a3'), 124))
  spark.stop()
  res = {'docs': len(pages) * args.copies, 'body_chars': chars, 'links': n_links, 'cores': args.cores, 'seconds': T}
  print(json.dumps(res, indent=1))
  with open(os.path.join(work, 'bench.json'), 'w') as f:
    json.dump(res, f, indent=1)


if __name__ == '__main__':
  main()
