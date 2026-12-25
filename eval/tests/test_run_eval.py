"""Tests for run_eval.py, make_split.py and plot_versions.py with fake engines.

Expected metric values are computed by hand in the comments, not with the
staff functions, so the harness wiring is checked independently.
Run from final_project/: ../.venv/bin/python -m pytest eval -q
"""
import csv
import json
import random
import socket
import threading
import time
from pathlib import Path

import pytest

from eval import run_eval
from eval.run_eval import COLUMNS, evaluate, summarize

FP = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- in-process
T1 = [str(i) for i in range(1, 11)]        # 10 relevant
T2 = ['1', '2', '3', '4']
T5 = [str(i) for i in range(50)]
FAKE_QUERIES = [
  ('test', 'q1', T1),
  ('test', 'q2', T2),
  ('train', 'q3', ['7']),
  ('train', 'q4', ['7']),
  ('train', 'q5', T5),
]


def fake_engine(q):
  if q == 'q1':   # 3 hits at the top of 10 results
    return [(i, 't') for i in ['1', '2', '3'] + [f'x{j}' for j in range(7)]]
  if q == 'q2':   # int ids: the harness must convert them and warn
    return [(1, 'a'), (2, 'b')]
  if q == 'q3':
    return []
  if q == 'q4':
    raise RuntimeError('boom')
  if q == 'q5':
    time.sleep(0.05)
    return [(str(i), 't') for i in range(30)]


# Hand-computed:
# q1: P@5 = 3/5 = .6; P@10 = 3/10 = .3; P@30 = 3/10 (10 returned), R@30 = 3/10,
#     F1 = .3; quality = 2/(1/.6 + 1/.3) = 2/5 = .4
# q2: P@5 = P@10 = 2/2 = 1; R@30 = 2/4 = .5; F1 = 2/(1 + 2) = .667;
#     quality = 2/(1 + 1/.667) = .800
# q3, q4: all 0, n_returned 0
# q5: P@5 = P@10 = 1; P@30 = 1, R@30 = 30/50 = .6, F1 = .75;
#     quality = 2/(1 + 1/.75) = .857
EXPECTED = {
  'q1': dict(n_returned=10, p5=0.6, p10=0.3, f1_30=0.3, quality=0.4),
  'q2': dict(n_returned=2, p5=1.0, p10=1.0, f1_30=0.667, quality=0.8),
  'q3': dict(n_returned=0, p5=0.0, p10=0.0, f1_30=0.0, quality=0.0),
  'q4': dict(n_returned=0, p5=0.0, p10=0.0, f1_30=0.0, quality=0.0),
  'q5': dict(n_returned=30, p5=1.0, p10=1.0, f1_30=0.75, quality=0.857),
}


def read_csv(path):
  with open(path, newline='') as f:
    r = csv.DictReader(f)
    return r.fieldnames, list(r)


def test_in_process_metrics_csv_and_summary(tmp_path, capsys):
  path = tmp_path / 'versions.csv'
  rows = evaluate(fake_engine, 'v00-fake', csv_path=path, queries=FAKE_QUERIES)
  out, err = capsys.readouterr()

  by_q = {r['query']: r for r in rows}
  for q, exp in EXPECTED.items():
    for k, v in exp.items():
      assert by_q[q][k] == v, (q, k, by_q[q][k], v)
  assert by_q['q5']['seconds'] >= 0.05
  assert [r['split'] for r in rows] == ['test', 'test', 'train', 'train', 'train']

  cols, logged = read_csv(path)
  assert cols == COLUMNS == ['version', 'timestamp', 'split', 'query', 'n_returned',
                             'p5', 'p10', 'f1_30', 'quality', 'seconds']
  assert len(logged) == 5
  assert all(r['version'] == 'v00-fake' for r in logged)
  assert float(logged[0]['quality']) == 0.4 and logged[0]['split'] == 'test'

  # Warnings: int ids, empty result, exception.
  assert 'not str' in err and "'q2'" in err
  assert 'empty result' in err and "'q3'" in err
  assert 'boom' in err

  # Summary: test quality (.4 + .8)/2 = .6, P@10 (.3 + 1)/2 = .65;
  #          train quality .857/3 = .286, P@10 1/3 = .333
  lines = {l.split()[0]: l.split() for l in out.splitlines() if l.startswith(('test ', 'train '))}
  assert lines['test'][2:6] == ['2', '0.600', '0.800', '0.650']
  assert lines['train'][2:6] == ['3', '0.286', '0.333', '0.333']


def test_version_guard_and_replace(tmp_path, capsys):
  path = tmp_path / 'versions.csv'
  evaluate(fake_engine, 'v00', csv_path=path, queries=FAKE_QUERIES)
  evaluate(fake_engine, 'v01', csv_path=path, queries=FAKE_QUERIES, splits=('test',))
  with pytest.raises(ValueError, match='already in'):
    evaluate(fake_engine, 'v00', csv_path=path, queries=FAKE_QUERIES)
  evaluate(fake_engine, 'v00', csv_path=path, queries=FAKE_QUERIES, replace=True,
           splits=('train',))
  _, logged = read_csv(path)
  assert [r['version'] for r in logged] == ['v01'] * 2 + ['v00'] * 3
  evaluate(fake_engine, 'v02', csv_path=path, queries=FAKE_QUERIES, log=False)
  assert len(read_csv(path)[1]) == 5


def test_summary_flags_slow_queries_and_low_p10(capsys):
  rows = [dict(split='test', query='slow', quality=0.0, p5=0.0, p10=0.0,
               f1_30=0.0, seconds=40.0),
          dict(split='test', query='fast', quality=0.5, p5=0.5, p10=0.2,
               f1_30=0.5, seconds=0.2)]
  s = summarize(rows, 'v')
  err = capsys.readouterr().err
  assert s['test']['over_35'] == ['slow']
  assert s['test']['mean_s'] == pytest.approx(20.1) and s['test']['max_s'] == 40.0
  assert "query over 35 s: 'slow'" in err
  assert 'not above 0.1' in err             # mean P@10 = 0.1


# ---------------------------------------------------------------- HTTP mode
def free_port():
  with socket.socket() as s:
    s.bind(('127.0.0.1', 0))
    return s.getsockname()[1]


@pytest.fixture(scope='module')
def fake_server():
  """A tiny Flask app that answers each training query with its first 10
  true ids (search, as str) or the same ids as int (search_body)."""
  from flask import Flask, request, jsonify
  from werkzeug.serving import make_server
  with open(FP / 'ir_project_skeleton' / 'queries_train.json') as f:
    qrels = json.load(f)
  app = Flask('fake')

  @app.route('/search')
  def search():
    return jsonify([[i, 'title'] for i in qrels[request.args['query']][:10]])

  @app.route('/search_body')
  def search_body():
    return jsonify([[int(i), 'title'] for i in qrels[request.args['query']][:10]])

  @app.route('/search_title')
  def search_title():
    return 'oops', 500

  port = free_port()
  srv = make_server('127.0.0.1', port, app)
  th = threading.Thread(target=srv.serve_forever, daemon=True)
  th.start()
  yield f'http://127.0.0.1:{port}', qrels
  srv.shutdown()


def expected_top10(n_true):
  # 10 returned, all relevant: P@5 = P@10 = 1; P@30 = 10/10 = 1;
  # R@30 = round(10/n, 3); F1 = round(2/(1 + 1/R), 3); quality likewise with P@5=1.
  r = round(10 / n_true, 3)
  f1 = round(2 / (1 + 1 / r), 3)
  return dict(p5=1.0, p10=1.0, f1_30=f1, quality=round(2 / (1 + 1 / f1), 3))


def test_http_cli(fake_server, tmp_path, capsys):
  url, qrels = fake_server
  path = tmp_path / 'v.csv'
  run_eval.main(['--url', url, '--version', 'v00-http', '--csv', str(path)])
  run_eval.main(['--url', url, '--version', 'v00-http', '--csv', str(path),
                 '--endpoint', 'search_body', '--split', 'test'])
  run_eval.main(['--url', url, '--version', 'v00-http', '--csv', str(path),
                 '--endpoint', 'search_title', '--split', 'test'])
  err = capsys.readouterr().err
  _, logged = read_csv(path)
  split = json.load(open(FP / 'eval' / 'split.json'))

  main_rows = [r for r in logged if r['version'] == 'v00-http']
  assert len(main_rows) == 30
  assert {r['query'] for r in main_rows if r['split'] == 'test'} == set(split['test'])
  for r in main_rows:
    exp = expected_top10(len(qrels[r['query']]))
    for k, v in exp.items():
      assert float(r[k]) == v, (r['query'], k)
    assert int(r['n_returned']) == 10
    assert 0 < float(r['seconds']) < 35

  # int ids from search_body: same scores after normalizing, plus a warning.
  body = [r for r in logged if r['version'] == 'v00-http-search_body']
  assert len(body) == 8
  assert all(float(r['p5']) == 1.0 for r in body)
  assert 'not str' in err

  # HTTP 500: logged as zeros with a warning.
  title = [r for r in logged if r['version'] == 'v00-http-search_title']
  assert len(title) == 8 and all(float(r['quality']) == 0 for r in title)
  assert 'HTTP 500' in err


def test_http_timeout(tmp_path):
  # A server that accepts and never answers: the harness must give up and log 0.
  s = socket.socket()
  s.bind(('127.0.0.1', 0))
  s.listen()
  url = f'http://127.0.0.1:{s.getsockname()[1]}'
  call = run_eval.http_engine(url, timeout=0.5)
  rows = evaluate(None, 'v-timeout', queries=[('test', 'q', ['1'])], log=False,
                  _timed_fn=call)
  s.close()
  assert rows[0]['quality'] == 0 and 0.4 < rows[0]['seconds'] < 5


# ---------------------------------------------------------------- split
def test_split_file():
  split = json.load(open(FP / 'eval' / 'split.json'))
  qrels = json.load(open(FP / 'ir_project_skeleton' / 'queries_train.json'))
  assert len(split['test']) == 8 and len(split['train']) == 22
  assert set(split['test']).isdisjoint(split['train'])
  assert set(split['test']) | set(split['train']) == set(qrels)
  # Reproducible from the recorded seed.
  assert sorted(random.Random(split['seed']).sample(sorted(qrels), 8)) == split['test']


# ---------------------------------------------------------------- plots
def test_plots(tmp_path):
  from eval import plot_versions
  path = tmp_path / 'versions.csv'
  evaluate(fake_engine, 'v00', csv_path=path, queries=FAKE_QUERIES, quiet=True)
  evaluate(fake_engine, 'v01', csv_path=path, queries=FAKE_QUERIES, quiet=True)
  plot_versions.main(['--csv', str(path), '--out', str(tmp_path)])
  for name in ('quality_per_version.png', 'time_per_version.png'):
    assert (tmp_path / name).stat().st_size > 10_000
