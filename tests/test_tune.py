"""eval/tune.py: tuned scores must equal what `search` returns with the result."""
from engine.config import merged
from eval.run_eval import score
from eval.tune import Tuner, best_overrides

QUERIES = [
  ('train', 'apple fruit', ['10', '30']),
  ('train', 'banana dessert', ['20']),
  ('train', 'cherry tree orchard', ['30', '7']),
  ('test', 'apple company', ['50']),
  ('test', 'durian smell', ['40']),
]
STAGES = [('stem', [True, False]), ('k1', [0.9, 2.0]), ('title_mode', ['bm25', 'distinct'])]


def _quality(eng, cfg, split):
  vals = [score(t, [i for i, _ in eng.search(q, cfg)])['quality']
          for sp, q, t in QUERIES if sp == split]
  return sum(vals) / len(vals)


def test_tuned_scores_match_search(eng):
  tuner = Tuner(eng, QUERIES, quiet=True)
  best, trials = tuner.run({}, STAGES)
  cfg = merged(best_overrides(best))
  assert abs(_quality(eng, cfg, 'train') - best['train']) < 1e-12
  assert abs(_quality(eng, cfg, 'test') - best['test']) < 1e-12
  assert best['weights']['body'] == 1.0
  # greedy keeps the best trial by train quality
  assert best['train'] >= max(t['train'] for t in trials) - 1e-12
  # every trial is reproducible too
  for t in trials:
    tc = merged(best_overrides(t))
    assert abs(_quality(eng, tc, 'train') - t['train']) < 1e-12


def test_weight_tuning_not_worse_than_start(eng):
  tuner = Tuner(eng, QUERIES, quiet=True)
  cfg = merged()
  pools = tuner.pools(cfg)
  start = tuner.mean(pools, dict(cfg['weights'], body=1.0), 'train')
  _, q = tuner.tune_weights(pools, [cfg['weights']])
  assert q >= start


def test_ablation_keys(eng):
  tuner = Tuner(eng, QUERIES, quiet=True)
  abl = tuner.ablation(merged())
  assert set(abl) == {f'{s} only' for s in ('body', 'title', 'anchor', 'pagerank', 'pageview')} | \
    {f'without {s}' for s in ('body', 'title', 'anchor', 'pagerank', 'pageview')}
