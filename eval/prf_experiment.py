"""Query expansion experiment: pseudo-relevance feedback from result titles.

  IR_DATA_DIR=data/full ../.venv/bin/python eval/prf_experiment.py --base t02-passes

Method, per query:
  1. first pass: `search` with the tuned config (from eval/results/tune_<base>.json);
  2. tokenize the titles of its top `k_docs` results with the config's tokenizer
     (stemmed or not), counting each word once per title;
  3. add the words found in at least `min_count` of those titles that are not in
     the query (at most `max_terms`, the most frequent first, ties by word), each
     with query weight `w`; original terms keep weight 1;
  4. second pass with the expanded terms (the engine's `expand` hook), same
     weights.
A grid over (k_docs, min_count, max_terms, w) is scored on the tuning split;
the held-out split is printed for the best setting only (by tuning quality).
Cost: one extra full search per query (the first pass).
"""
import argparse
import itertools
import json
import sys
import time
from collections import Counter
from pathlib import Path

FP = Path(__file__).resolve().parents[1]
if str(FP) not in sys.path:
  sys.path.insert(0, str(FP))
from eval.run_eval import load_queries, score  # noqa: E402

GRID = dict(k_docs=[5, 10, 20], min_count=[2, 3], max_terms=[3, 5, 10], w=[0.1, 0.2, 0.35, 0.5])


def prf_terms(eng, cfg, query, first_rows, k_docs, min_count, max_terms):
  from engine.tokenize import tokenize, tokenize_stem
  tok = tokenize_stem if cfg['stem'] else tokenize
  q = set(tok(query))
  cnt = Counter()
  for t in eng.dt.titles(first_rows[:k_docs]):
    cnt.update(set(tok(t)) - q)
  cand = sorted((-n, w) for w, n in cnt.items() if n >= min_count)
  return [w for _, w in cand[:max_terms]]


def expander(extra, w):
  def fn(terms, engine, cfg, field):
    out = dict(terms)
    for t in extra:
      out.setdefault(t, w)
    return out
  return fn


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--base', required=True, help='tune_<base>.json with the config to expand')
  args = ap.parse_args()
  from engine import get_engine
  from engine.config import merged
  eng = get_engine()
  base = json.load(open(FP / 'eval' / 'results' / f'tune_{args.base}.json'))
  cfg = merged(base['best'])
  queries = load_queries()

  first = {}
  for _, q, _ in queries:
    first[q] = eng.search_rows(q, cfg)[0]

  def run(k_docs, min_count, max_terms, w, split):
    vals, extras = [], {}
    for sp, q, true in queries:
      if sp != split:
        continue
      extra = prf_terms(eng, cfg, q, first[q], k_docs, min_count, max_terms)
      extras[q] = extra
      rows = eng.search_rows(q, dict(cfg, expand=expander(extra, w)))[0]
      vals.append(score(true, [str(i) for i in eng.dt.doc_ids[rows].tolist()])['quality'])
    return sum(vals) / len(vals), extras

  base_train = run(0, 99, 0, 0.0, 'train')[0]
  base_test = run(0, 99, 0, 0.0, 'test')[0]
  print(f'no expansion: train {base_train:.4f} held-out {base_test:.4f}')
  results = []
  t0 = time.time()
  for k, m, n, w in itertools.product(*GRID.values()):
    q, _ = run(k, m, n, w, 'train')
    results.append((q, k, m, n, w))
    print(f'  k_docs={k:2d} min_count={m} max_terms={n:2d} w={w:<4}  train {q:.4f}', flush=True)
  results.sort(key=lambda r: -r[0])
  q, k, m, n, w = results[0]
  test, extras = run(k, m, n, w, 'test')
  _, extras_tr = run(k, m, n, w, 'train')
  print(f'\nbest by tuning split: k_docs={k} min_count={m} max_terms={n} w={w}: '
        f'train {q:.4f} (no expansion {base_train:.4f}), held-out {test:.4f} (no expansion {base_test:.4f})')
  print(f'grid took {time.time() - t0:.0f}s')
  for qq, ex in list({**extras_tr, **extras}.items()):
    print(f'  {qq!r}: +{ex}')
  out = FP / 'eval' / 'results' / f'prf_{args.base}.json'
  json.dump({'base': args.base, 'no_expansion': [base_train, base_test],
             'best': dict(k_docs=k, min_count=m, max_terms=n, w=w, train=q, test=test),
             'grid': results, 'extras': {**extras_tr, **extras}}, open(out, 'w'), indent=1)
  print('wrote', out)


if __name__ == '__main__':
  main()
