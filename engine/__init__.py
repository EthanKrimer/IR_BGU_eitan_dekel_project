"""Search engine package.

In-process API (for the frontend and the eval harness):
  from engine import get_engine, search
  eng = get_engine()                    # loads $IR_DATA_DIR once
  search('query', {'k1': 1.5})          # [(str_id, title)], top 100
  c = eng.candidates('query', cfg)      # pool + per-signal scores in [0, 1]
  rows, scores = eng.rank_candidates(c, weights)   # rerank without re-reading postings
  eng.dt.results(rows)                  # -> [(str_id, title)]

Kept free of heavy imports so `engine.tokenize` can be shipped to Spark alone.
"""
import os

_ENGINE = None


def default_data_dir():
  return os.environ.get('IR_DATA_DIR') or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'full')


def get_engine(data_dir=None):
  """The process-wide Engine for `data_dir` (default $IR_DATA_DIR)."""
  global _ENGINE
  data_dir = data_dir or default_data_dir()
  if _ENGINE is None or _ENGINE.data_dir != data_dir:
    from .core import Engine
    _ENGINE = Engine(data_dir)
  return _ENGINE


def search(query, config=None):
  """`search` with SEARCH_CONFIG (+ overrides). Fits eval/run_eval.py:
  evaluate(engine.search, ...) or --callable engine:search."""
  return get_engine().search(query, config)


def searcher(config):
  """A one-argument search function with fixed config overrides, for
  evaluate(searcher({'k1': 1.5}), 'v03-bm25-k1.5', splits=('train',))."""
  cfg = dict(config)
  return lambda query: get_engine().search(query, cfg)


def search_body(query):
  return get_engine().search_body(query)


def search_title(query):
  return get_engine().search_title(query)


def search_anchor(query):
  return get_engine().search_anchor(query)
