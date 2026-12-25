"""Make eval/split.json: a fixed random split of the 30 training queries.

8 held-out queries ("test", for reporting) and 22 tuning queries ("train").
Re-running with the same seed reproduces the same split.

Usage (from final_project/): ../.venv/bin/python eval/make_split.py
"""
import json
import random
from pathlib import Path

FP = Path(__file__).resolve().parents[1]
QUERIES = FP / 'ir_project_skeleton' / 'queries_train.json'
OUT = FP / 'eval' / 'split.json'
SEED = 6503
N_TEST = 8


def main():
  with open(QUERIES) as f:
    queries = sorted(json.load(f))           # sorted: independent of file order
  test = sorted(random.Random(SEED).sample(queries, N_TEST))
  train = [q for q in queries if q not in test]
  split = {'seed': SEED, 'method': 'random.Random(seed).sample(sorted(queries), 8)',
           'source': 'ir_project_skeleton/queries_train.json',
           'test': test, 'train': train}
  with open(OUT, 'w') as f:
    json.dump(split, f, indent=1)
  print(f'{len(test)} test, {len(train)} train -> {OUT}')
  for q in test:
    print('  test:', q)


if __name__ == '__main__':
  main()
