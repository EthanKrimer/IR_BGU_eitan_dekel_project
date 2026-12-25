import importlib
import sys
from pathlib import Path

import pytest

FP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FP))
sys.path.insert(0, str(FP / 'tests'))

import make_synth  # noqa: E402
from engine.core import Engine  # noqa: E402


@pytest.fixture(scope='session')
def synth_dir(tmp_path_factory):
  return make_synth.build(tmp_path_factory.mktemp('synth') / 'data')


@pytest.fixture(scope='session')
def eng(synth_dir):
  return Engine(str(synth_dir))


@pytest.fixture(scope='session')
def client(synth_dir):
  mp = pytest.MonkeyPatch()
  mp.setenv('IR_DATA_DIR', str(synth_dir))
  import engine
  engine._ENGINE = None
  sys.modules.pop('search_frontend', None)
  sf = importlib.import_module('search_frontend')
  sf.app.config['TESTING'] = False  # exercise the real error handlers
  # Flask 2.0.2's app.test_client() breaks on Werkzeug >= 2.1 (EnvironBuilder
  # lost `as_tuple`), and the VM pins the same pair; Werkzeug's own test
  # client drives the identical WSGI app.
  from werkzeug.test import Client
  yield Client(sf.app, sf.app.response_class)
  mp.undo()
