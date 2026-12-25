"""Query-expansion hook (D6). No expander is implemented yet.

An expander is called once per field as fn(terms, engine, cfg, field):
`terms` is a dict term -> query weight, already tokenized with the tokenizer of
that field's index (`field` is 'body', 'title' or 'anchor'; engine.field_index
tells which index and tokenizer are in use). It returns a new dict term ->
weight; added terms normally get weights below 1. It runs before any posting
list is read, so it may consult the index (df, vocabulary) cheaply. Register
named expanders in EXPANDERS with @register, or pass a callable as
cfg['expand'].
"""

EXPANDERS = {}


def register(name):
  def deco(fn):
    EXPANDERS[name] = fn
    return fn
  return deco


def apply(terms, engine, cfg, field):
  exp = cfg.get('expand')
  if not exp:
    return terms
  fn = exp if callable(exp) else EXPANDERS[exp]
  return fn(dict(terms), engine, cfg, field)
