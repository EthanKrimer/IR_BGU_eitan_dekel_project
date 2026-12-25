"""The single config dict for `search`. Tuning overrides keys of this dict.

Signals (each scaled to [0, 1] per query, see engine/core.py):
  body      BM25 on body (body_stem/ when stem=True and present, else body/)
  title     title match (`title_mode`: 'bm25' or 'distinct')
  anchor    anchor match (`anchor_mode`: 'bm25' or 'distinct')
  pagerank  log1p(pr / mean_pr) / log1p(max_pr / mean_pr)
  pageview  log1p(pv) / log1p(max_pv)
Final score = sum of weights[s] * signal[s] over a candidate pool (the union
of the top `pool_size` docs by body, title and anchor). The pool does not
depend on the weights, so `Engine.candidates` + `rank_candidates` reproduce
`search` exactly for any weights.
"""

# v03, tuned on the 22 tuning queries by eval/tune.py (eval/results/tune_t02-passes.json,
# 2026-12-24): tuning quality 0.608, held-out 0.633. The untuned v01 defaults were
# k1 1.2, b 0.75, title 1.2/0.75, anchor 1.2/0.5, weights 1/0.6/0.4/0.15/0.15.
SEARCH_CONFIG = {
  'stem': True,            # use *_stem indexes + tokenize_stem when present
  'k1': 0.9, 'b': 0.5,     # body BM25
  'title_mode': 'bm25', 'title_k1': 0.6, 'title_b': 0.75,
  'anchor_mode': 'bm25', 'anchor_k1': 2.0, 'anchor_b': 0.75,
  'pool_size': 500,
  'weights': {'body': 1.0, 'title': 0.05, 'anchor': 0.2,
              'pagerank': 0.0, 'pageview': 1.0},
  'expand': None,          # None, a registered name (engine/expand.py) or a callable
  'k': 100,
}


def merged(overrides=None):
  """SEARCH_CONFIG with `overrides` applied ('weights' is merged key by key)."""
  cfg = dict(SEARCH_CONFIG)
  cfg['weights'] = dict(SEARCH_CONFIG['weights'])
  for k, v in (overrides or {}).items():
    if k == 'weights':
      cfg['weights'].update(v)
    else:
      cfg[k] = v
  return cfg
