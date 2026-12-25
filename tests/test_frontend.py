"""Flask routes of search_frontend.py on the synthetic corpus (app.test_client())."""
import pytest


def get(client, route, q):
  r = client.get(f'/{route}', query_string={'query': q})
  assert r.status_code == 200 and r.is_json
  return r.get_json()


@pytest.mark.parametrize('route', ['search', 'search_body', 'search_title', 'search_anchor'])
def test_query_routes_return_str_id_title_pairs(client, route):
  res = get(client, route, 'apple banana cherry')
  assert res
  for item in res:
    assert isinstance(item, list) and len(item) == 2
    assert isinstance(item[0], str) and item[0].isdigit()
    assert isinstance(item[1], str)
  pred, _ = zip(*res)  # what the staff tester does


def test_route_values(client):
  assert get(client, 'search_body', 'apple') == [
    ['10', 'Apple Banana'], ['50', 'Apple Inc'], ['30', 'Cherry Tree'], ['7', 'Orchard History']]
  assert [i for i, _ in get(client, 'search_title', 'apple banana')] == ['10', '20', '50']
  assert [i for i, _ in get(client, 'search_anchor', 'apple fruit')] == ['10', '50']
  assert get(client, 'search_title', 'Durián') == [['40', 'Durián']]
  assert len(get(client, 'search', 'apple')) >= 4


@pytest.mark.parametrize('route', ['search', 'search_body', 'search_title', 'search_anchor'])
def test_empty_query(client, route):
  assert get(client, route, '') == []
  assert client.get(f'/{route}').get_json() == []


def test_search_never_empty_but_fixed_methods_may_be(client):
  for q in ['of the', 'zzzz qqqq', 'a', '!!!', 'history']:
    assert len(get(client, 'search', q)) > 0, q
  assert get(client, 'search_body', 'of the') == []
  assert get(client, 'search_title', 'zzzz') == []


def test_get_pagerank(client):
  r = client.post('/get_pagerank', json=[50, 40, 10, 12345, 7])
  assert r.status_code == 200 and r.get_json() == [3.5, 0.0, 2.0, 0.0, 0.5]
  assert all(isinstance(v, float) for v in r.get_json())
  assert client.post('/get_pagerank', json=[]).get_json() == []
  assert client.post('/get_pagerank', json=['10', 'x']).get_json() == [2.0, 0.0]


def test_get_pageview(client):
  r = client.post('/get_pageview', json=[50, 30, 1000, 7])
  assert r.status_code == 200 and r.get_json() == [123456789012, 0, 77, 100]
  assert all(isinstance(v, int) for v in r.get_json())
  assert client.post('/get_pageview', json=[]).get_json() == []


@pytest.mark.parametrize('route', ['get_pagerank', 'get_pageview'])
def test_bad_post_bodies_do_not_crash(client, route):
  r = client.post(f'/{route}')                       # no body / content type
  assert r.get_json() == [] and r.status_code >= 400
  r = client.post(f'/{route}', data='not json', content_type='application/json')
  assert r.get_json() == [] and r.status_code == 400
  r = client.post(f'/{route}', json=5)               # not a list
  assert r.get_json() == [] and r.status_code == 500
  r = client.post(f'/{route}', json=None)
  assert r.get_json() == []
  # The server still answers afterwards.
  assert client.post(f'/{route}', json=[10]).status_code == 200


def test_unknown_route_and_method(client):
  assert client.get('/nope').status_code == 404
  assert client.get('/get_pagerank').status_code == 405
