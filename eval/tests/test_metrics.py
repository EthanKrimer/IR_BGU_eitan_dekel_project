"""The staff asserts from run_frontend_in_colab.ipynb cell 10, verbatim."""
from eval.metrics import (average_precision, precision_at_k, recall_at_k,
                          f1_at_k, results_quality)


def test_staff_asserts():
  assert precision_at_k(range(10), [1,2,3] , 2) == 1.0
  assert recall_at_k(   range(10), [10,5,3], 2) == 0.1
  assert precision_at_k(range(10), []      , 2) == 0.0
  assert precision_at_k([],        [1,2,3],  5) == 0.0
  assert recall_at_k(   [],        [10,5,3], 2) == 1.0
  assert recall_at_k(   range(10), [],       2) == 0.0
  assert f1_at_k(       [],        [1,2,3],  5) == 0.0
  assert f1_at_k(       range(10), [],       2) == 0.0
  assert f1_at_k(       range(10), [0,1,2],  2) == 0.333
  assert f1_at_k(       range(50), range(5), 30) == 0.182
  assert f1_at_k(       range(50), range(10), 30) == 0.333
  assert f1_at_k(       range(50), range(30), 30) == 0.75
  assert results_quality(range(50), range(5))  == 0.308
  assert results_quality(range(50), range(10)) == 0.5
  assert results_quality(range(50), range(30)) == 0.857
  assert results_quality(range(50), [-1]*5 + list(range(5,30))) == 0.0
