"""Measure the report's major versions the same way: in-process on one machine.

  IR_DATA_DIR=~/data python eval/measure_versions.py --engine-root DIR --set old --csv OUT.csv

`--engine-root` is a directory holding the `engine/` package to import (the
current one, or an older commit's, extracted with `git archive`). Each version
is run once unlogged over all 30 queries (warm-up, so the OS page cache is in
the same state for every version), then once logged with eval/run_eval.py's
`evaluate` (staff metrics, wall time per query). Quality does not depend on the
machine; the time is the server-side time without network.

Version sets:
  old (engine of commit 3511b7d, before the speed work):
    V1-tfidf-body       search_body (TF-IDF cosine on the body)
    V2-bm25-signals     search with the untuned v01 config
    V3-tuned            search, tuned without stemming (tune_t01-stages.json)
    V4-tuned-stem       search, tuned with stemming (tune_t02-passes.json)
  new (current engine):
    V5-fast             V4's config on the optimized engine (= SEARCH_CONFIG)
    V1-tfidf-body-fast  search_body on the optimized engine
    E1-title-prf        V5 + title pseudo-relevance feedback (eval/prf_experiment.py,
                        best setting on the tuning split), not adopted
"""
import argparse
import json
import sys
from pathlib import Path

FP = Path(__file__).resolve().parents[1]

V01 = {'stem': True, 'k1': 1.2, 'b': 0.75, 'title_mode': 'bm25', 'title_k1': 1.2, 'title_b': 0.75,
       'anchor_mode': 'bm25', 'anchor_k1': 1.2, 'anchor_b': 0.5, 'pool_size': 500,
       'weights': {'body': 1.0, 'title': 0.6, 'anchor': 0.4, 'pagerank': 0.15, 'pageview': 0.15},
       'expand': None, 'k': 100}
PRF = dict(k_docs=10, min_count=2, max_terms=3, w=0.35)


def best(name):
  return json.load(open(FP / 'eval' / 'results' / f'tune_{name}.json'))['best']


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--engine-root', required=True)
  ap.add_argument('--set', choices=['old', 'new'], required=True)
  ap.add_argument('--csv', required=True)
  ap.add_argument('--prefix', default='vm-')
  args = ap.parse_args()
  sys.path.insert(0, str(FP))
  sys.path.insert(0, str(Path(args.engine_root).resolve()))
  import engine
  assert Path(engine.__file__).resolve().is_relative_to(Path(args.engine_root).resolve()), engine.__file__
  from engine import get_engine
  from eval.run_eval import evaluate
  eng = get_engine()
  t02 = best('t02-passes')

  if args.set == 'old':
    versions = [
      ('V1-tfidf-body', eng.search_body),
      ('V2-bm25-signals', lambda q: eng.search(q, V01)),
      ('V3-tuned', lambda q: eng.search(q, best('t01-stages'))),
      ('V4-tuned-stem', lambda q: eng.search(q, t02)),
    ]
  else:
    from eval.prf_experiment import prf_terms, expander

    def prf(q):
      first = eng.search_rows(q, t02)[0]
      extra = prf_terms(eng, dict(t02), q, first, PRF['k_docs'], PRF['min_count'], PRF['max_terms'])
      return eng.search(q, dict(t02, expand=expander(extra, PRF['w'])))
    versions = [
      ('V5-fast', lambda q: eng.search(q, t02)),
      ('V1-tfidf-body-fast', eng.search_body),
      ('E1-title-prf', prf),
    ]
  for name, fn in versions:
    evaluate(fn, name, log=False, quiet=True)          # warm-up
    evaluate(fn, args.prefix + name, csv_path=args.csv, replace=True, quiet=True)


if __name__ == '__main__':
  main()
