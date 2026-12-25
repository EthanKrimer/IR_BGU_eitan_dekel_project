"""Tune `search` on the tuning split; report the held-out split (D6).

    IR_DATA_DIR=data/full ../.venv/bin/python eval/tune.py --name t01
    ../.venv/bin/python eval/tune.py --data data/full --expand none,rm3 --name t02

How it works:
- A "pool config" is every config key except the weights (stem, BM25 k1/b,
  title/anchor modes, expand, pool size). For one pool config the candidate
  pool of each query and its per-signal scores are computed once
  (Engine.candidates). Ranking that pool under any weights
  (Engine.rank_candidates) is exactly what `search` returns, so weight search
  costs no posting reads.
- Weights: coordinate ascent on the mean tuning-split quality (the staff
  harmonic mean of P@5 and F1@30). body stays at 1.0 because only the ratios
  between weights matter. Each pass tries every grid value for each of
  title, anchor, pagerank and pageview in turn, keeping a value only if it
  strictly improves; it stops after a pass with no change. Two starts: the
  current SEARCH_CONFIG weights, and body-only.
- Pool configs: greedy, one key at a time in STAGES order. Each value of the
  key is tried with the others at their best so far, and the weights are
  re-tuned for every trial. The whole list is repeated until a pass changes
  nothing (--passes, default 3). Pools are memoized.
- Held-out queries are scored for every trial and printed, but never used to
  pick anything. Picking by them would make the held-out number meaningless.

Writes eval/results/tune_<name>.json: the best overrides (pass them to
engine.searcher or put them in SEARCH_CONFIG), train/test quality, and every
trial. Nothing goes to versions.csv; log the chosen config afterwards with
run_eval.evaluate(searcher(best), '<version>') so the timing is real.
"""
import argparse
import json
import sys
import time
from pathlib import Path

FP = Path(__file__).resolve().parents[1]
if str(FP) not in sys.path:
  sys.path.insert(0, str(FP))
from eval.run_eval import load_queries, score  # noqa: E402

TUNED = ('title', 'anchor', 'pagerank', 'pageview')
WEIGHT_GRID = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
STAGES = [
  ('stem', [True, False]),
  ('k1', [0.9, 1.2, 1.6, 2.0]),
  ('b', [0.5, 0.75, 0.9]),
  ('title_mode', ['bm25', 'distinct']),
  ('anchor_mode', ['bm25', 'distinct']),
  ('anchor_b', [0.3, 0.5, 0.75]),
  ('anchor_k1', [0.6, 1.2, 2.0]),
  ('title_k1', [0.6, 1.2, 2.0]),
  ('title_b', [0.25, 0.5, 0.75]),
  ('pool_size', [300, 500, 1000]),
]
SHORT = {'title': 'ti', 'anchor': 'an', 'pagerank': 'pr', 'pageview': 'pv'}
POOL_KEYS = ('stem', 'k1', 'b', 'title_mode', 'title_k1', 'title_b',
             'anchor_mode', 'anchor_k1', 'anchor_b', 'pool_size', 'expand')


class Tuner:
  def __init__(self, eng, queries, quiet=False):
    """queries: [(split, query, true_ids)] as run_eval.load_queries gives."""
    self.eng = eng
    self.queries = queries
    self.quiet = quiet
    self._pools = {}

  def pools(self, cfg):
    """Candidates of every query under cfg's pool keys (memoized)."""
    key = tuple((k, cfg.get(k)) for k in POOL_KEYS)
    if key not in self._pools:
      t = time.perf_counter()
      self._pools[key] = [(self.eng.candidates(q, cfg), q, cfg) for _, q, _ in self.queries]
      if not self.quiet:
        print(f'  pools {dict(key)}: {time.perf_counter() - t:.1f}s', flush=True)
    return self._pools[key]

  def per_query(self, pools, weights, k=100):
    out = []
    for (c, q, cfg), (split, _, true_ids) in zip(pools, self.queries):
      if len(c.rows):
        rows = self.eng.rank_candidates(c, weights, k)[0]
      else:   # empty pool: search's fallback (other tokenizer, then PageRank)
        rows = self.eng.search_rows(q, dict(cfg, weights=weights, k=k))[0]
      pred = [str(i) for i in self.eng.dt.doc_ids[rows].tolist()]
      out.append((split, score(true_ids, pred)))
    return out

  def mean(self, pools, weights, split, metric='quality'):
    vals = [s[metric] for sp, s in self.per_query(pools, weights) if sp == split]
    return sum(vals) / len(vals) if vals else 0.0

  def tune_weights(self, pools, starts):
    best_w, best_q = None, -1.0
    for start in starts:
      w = dict(start, body=1.0)
      q = self.mean(pools, w, 'train')
      changed = True
      while changed:
        changed = False
        for s in TUNED:
          for v in WEIGHT_GRID:
            if v == w.get(s, 0.0):
              continue
            trial = dict(w, **{s: v})
            tq = self.mean(pools, trial, 'train')
            if tq > q + 1e-9:
              w, q, changed = trial, tq, True
      if q > best_q + 1e-9:
        best_w, best_q = w, q
    return best_w, best_q

  def evaluate(self, cfg):
    """Tune weights for cfg's pools; return a trial record."""
    pools = self.pools(cfg)
    starts = [cfg['weights'], {'body': 1.0}]
    w, q_train = self.tune_weights(pools, starts)
    rec = {k: cfg.get(k) for k in POOL_KEYS}
    rec['weights'] = w
    rec['train'] = q_train
    rec['test'] = self.mean(pools, w, 'test')
    rec['train_p5'] = self.mean(pools, w, 'train', 'p5')
    rec['test_p5'] = self.mean(pools, w, 'test', 'p5')
    rec['train_f1_30'] = self.mean(pools, w, 'train', 'f1_30')
    rec['test_f1_30'] = self.mean(pools, w, 'test', 'f1_30')
    return rec

  def run(self, base_cfg, stages=STAGES, passes=3):
    """Greedy over the stages, repeated until a full pass changes nothing
    (at most `passes` passes), so early choices (e.g. stem) are re-tested
    after later keys moved."""
    from engine.config import merged
    cur = merged(base_cfg)
    best = self.evaluate(cur)
    trials = [dict(best, stage='start', pass_=0)]
    self._print(trials[-1])
    for n in range(1, passes + 1):
      before = best
      for key, values in stages:
        for v in values:
          if v == cur.get(key):
            continue
          cfg = dict(cur, **{key: v})
          rec = self.evaluate(cfg)
          trials.append(dict(rec, stage=key, pass_=n))
          self._print(trials[-1])
          if rec['train'] > best['train'] + 1e-9:
            best, cur = rec, dict(cfg, weights=rec['weights'])
        cur = dict(cur, weights=best['weights'])
      if best is before:
        break
    return best, trials

  def ablation(self, cfg):
    """Each signal alone and all-but-one, under cfg's pools and weights."""
    pools = self.pools(cfg)
    w = cfg['weights']
    out = {}
    for s in ('body',) + TUNED:
      out[s + ' only'] = (self.mean(pools, {s: 1.0}, 'train'), self.mean(pools, {s: 1.0}, 'test'))
      wo = dict(w, **{s: 0.0})
      out['without ' + s] = (self.mean(pools, wo, 'train'), self.mean(pools, wo, 'test'))
    return out

  def _print(self, r):
    if self.quiet:
      return
    w = ' '.join(f'{SHORT[s]}={r["weights"].get(s, 0):g}' for s in TUNED)
    print(f'[{r["stage"]:11s}] train {r["train"]:.4f}  test {r["test"]:.4f}  '
          f'p{r["pass_"]} stem={r["stem"]} k1={r["k1"]} b={r["b"]} t={r["title_mode"]} '
          f't={r["title_k1"]}/{r["title_b"]} a={r["anchor_mode"]}/{r["anchor_k1"]}/{r["anchor_b"]} '
          f'pool={r["pool_size"]} exp={r["expand"]}  {w}', flush=True)


def best_overrides(best):
  return {k: best[k] for k in POOL_KEYS + ('weights',)}


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--data', help='data dir (default $IR_DATA_DIR)')
  ap.add_argument('--name', required=True, help='output eval/results/tune_<name>.json')
  ap.add_argument('--expand', default='', help="comma list of expanders to try as a last "
                  "stage, 'none' for no expansion (e.g. none,rm3)")
  ap.add_argument('--no-stages', action='store_true', help='only tune weights of SEARCH_CONFIG')
  ap.add_argument('--passes', type=int, default=3, help='max greedy passes over the stages')
  args = ap.parse_args(argv)

  from engine import get_engine
  eng = get_engine(args.data)
  stages = [] if args.no_stages else list(STAGES)
  if args.expand:
    stages.append(('expand', [None if e == 'none' else e for e in args.expand.split(',')]))
  tuner = Tuner(eng, load_queries())
  t = time.perf_counter()
  best, trials = tuner.run({}, stages, args.passes)
  abl = tuner.ablation(dict(best_overrides(best)))
  print(f'\nbest (by tuning split): train {best["train"]:.4f}  held-out {best["test"]:.4f}')
  print(json.dumps(best_overrides(best)))
  print('ablation (train, held-out):')
  for k, (a, b) in abl.items():
    print(f'  {k:18s} {a:.4f}  {b:.4f}')
  out = FP / 'eval' / 'results' / f'tune_{args.name}.json'
  out.parent.mkdir(parents=True, exist_ok=True)
  with open(out, 'w') as f:
    json.dump({'best': best_overrides(best), 'train': best['train'], 'test': best['test'],
               'ablation': abl, 'trials': trials, 'seconds': time.perf_counter() - t}, f, indent=1)
  print('wrote', out)


if __name__ == '__main__':
  main()
