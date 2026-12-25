"""Reranking experiment: blend a local embedding (or cross-encoder) similarity
between the query and each result's title into the final `search` ranking.

  IR_DATA_DIR=data/full ../.venv/bin/python eval/rerank_experiment.py

Per query: the top POOL results of `search` (SEARCH_CONFIG) with their combined
scores s; the model scores sim(query, title) for each; the top N of them are
reordered by
    (1 - lam) * s / max(s) + lam * sim'      (sim' = sim scaled to [0, 1] per query)
and results below N keep their order. (N, lam) is chosen on the tuning split;
the held-out split is printed for that choice only. Titles are the only article
text available locally (bodies are not stored outside the parquet files).
Model time is measured with torch limited to 2 threads (the VM has 2 vCPUs).
"""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

FP = Path(__file__).resolve().parents[1]
if str(FP) not in sys.path:
  sys.path.insert(0, str(FP))
from eval.run_eval import load_queries, score  # noqa: E402

POOL = 100
MODELS = [
  ('bi', 'sentence-transformers/all-MiniLM-L6-v2'),
  ('bi', 'BAAI/bge-small-en-v1.5'),
  ('cross', 'cross-encoder/ms-marco-MiniLM-L-6-v2'),
]
NS = [10, 20, 30, 50, 100]
LAMS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]


def main():
  import torch
  torch.set_num_threads(2)
  from sentence_transformers import SentenceTransformer, CrossEncoder
  from engine import get_engine
  from engine.config import merged
  eng = get_engine()
  cfg = merged()
  queries = load_queries()

  base = {}
  for _, q, _ in queries:
    c = eng.candidates(q, cfg)
    rows, s = eng.rank_candidates(c, cfg['weights'], POOL)
    base[q] = (rows, s, eng.dt.titles(rows))

  def quality(q, true, order):
    rows = base[q][0][order]
    return score(true, [str(i) for i in eng.dt.doc_ids[rows].tolist()])['quality']

  report = {}
  for kind, name in MODELS:
    t0 = time.time()
    model = SentenceTransformer(name, device='cpu') if kind == 'bi' else CrossEncoder(name, device='cpu')
    load_s = time.time() - t0
    sims, secs = {}, []
    for _, q, _ in queries:
      titles = base[q][2]
      t = time.perf_counter()
      if kind == 'bi':
        e = model.encode([q] + titles, normalize_embeddings=True, batch_size=128)
        sim = e[1:] @ e[0]
      else:
        sim = np.asarray(model.predict([(q, t_) for t_ in titles], batch_size=128))
      secs.append(time.perf_counter() - t)
      sims[q] = np.asarray(sim, dtype=np.float64)

    def run(n, lam, split):
      vals = []
      for sp, q, true in queries:
        if sp != split:
          continue
        rows, s, _ = base[q]
        sim = sims[q]
        k = min(n, len(rows))
        sn = s[:k] / s[0] if len(s) and s[0] > 0 else s[:k]
        sm = sim[:k]
        sm = (sm - sm.min()) / (sm.max() - sm.min()) if k > 1 and sm.max() > sm.min() else np.zeros(k)
        mix = (1 - lam) * sn + lam * sm
        order = np.concatenate([np.argsort(-mix, kind='stable'), np.arange(k, len(rows))])
        vals.append(quality(q, true, order))
      return sum(vals) / len(vals)

    no_train, no_test = run(POOL, 0.0, 'train'), run(POOL, 0.0, 'test')
    grid = sorted(((run(n, lam, 'train'), n, lam) for n, lam in itertools.product(NS, LAMS)),
                  key=lambda r: (-r[0], r[2]))
    tr, n, lam = grid[0]
    te = run(n, lam, 'test')
    print(f'\n{name} ({kind}): load {load_s:.1f}s, model time per query mean '
          f'{1000 * np.mean(secs):.0f} ms, max {1000 * max(secs):.0f} ms (2 threads, {POOL} titles)')
    print(f'  no rerank: train {no_train:.4f} held-out {no_test:.4f}')
    print(f'  best by tuning split: N={n} lam={lam}: train {tr:.4f} held-out {te:.4f}')
    print('  top 5 settings (train):', [(round(a, 4), b, c) for a, b, c in grid[:5]])
    print('  lam=1 (pure model order) at N=100: train %.4f held-out %.4f'
          % (run(100, 1.0, 'train'), run(100, 1.0, 'test')))
    report[name] = dict(kind=kind, ms_mean=1000 * float(np.mean(secs)), ms_max=1000 * max(secs),
                        no_rerank=[no_train, no_test], best=dict(N=n, lam=lam, train=tr, test=te),
                        grid=grid)
  out = FP / 'eval' / 'results' / 'rerank_titles.json'
  json.dump(report, open(out, 'w'), indent=1)
  print('wrote', out)


if __name__ == '__main__':
  main()
