"""Per-article tables (PLAN.md `doc_table/` and `pv/`) as sorted numpy arrays.

Every array is aligned to `doc_ids` (sorted ascending), so an article's row is
`np.searchsorted(doc_ids, id)`, and row order equals id order (the engine's
tie-breaks rely on that). For speed, `rows()` instead reads a dense int32
lookup array `row_of[id]` (-1 where the id is not an article), built at load
when the largest id is below ROW_LUT_MAX_ID: on the full corpus (max id
68,380,237) it is 261 MiB and maps a 900k-entry posting list ~6x faster than
searchsorted. Page views come in their own sorted (pv_ids,
pv_counts) arrays; they are aligned to doc_ids once at load (`pv`), and kept
as-is for `get_pageview`, which answers for any id the page-view dump has.
"""
import logging
import os

import numpy as np

log = logging.getLogger(__name__)

_OPTIONAL_INT = ('body_len', 'body_stem_len', 'title_len', 'anchor_len')
ROW_LUT_MAX_ID = 1 << 28   # 1 GiB of int32 at most; above that, searchsorted


class DocTable:
  def __init__(self, data_dir, row_lookup=True):
    d = os.path.join(data_dir, 'doc_table')
    if not os.path.exists(os.path.join(d, 'doc_ids.npy')):
      raise FileNotFoundError(f'{d}/doc_ids.npy is required')
    self.doc_ids = np.load(os.path.join(d, 'doc_ids.npy')).astype(np.int64)
    if len(self.doc_ids) > 1 and not np.all(np.diff(self.doc_ids) > 0):
      raise ValueError('doc_ids.npy must be sorted ascending and unique')
    self.N = len(self.doc_ids)
    self.missing = []
    self.max_id = int(self.doc_ids[-1]) if self.N else -1
    self.row_of = None
    if row_lookup:
      self.build_row_lookup()

    def opt(name, dtype, default=0):
      p = os.path.join(d, name + '.npy')
      if os.path.exists(p):
        a = np.load(p)
        if len(a) != self.N:
          raise ValueError(f'{name}.npy has {len(a)} rows, doc_ids has {self.N}')
        return a.astype(dtype, copy=False)
      self.missing.append(name)
      return None

    for name in _OPTIONAL_INT:
      setattr(self, name, opt(name, np.int32))
    self.body_norm = opt('body_norm', np.float32)
    pr = opt('pagerank', np.float32)
    self.pagerank = pr if pr is not None else np.zeros(self.N, np.float32)

    # Titles: one utf-8 blob + N+1 offsets.
    tb, to = os.path.join(d, 'titles.bin'), os.path.join(d, 'title_offsets.npy')
    if os.path.exists(tb) and os.path.exists(to):
      with open(tb, 'rb') as f:
        self._titles = f.read()
      self._title_off = np.load(to).astype(np.int64)
      if len(self._title_off) != self.N + 1:
        raise ValueError('title_offsets.npy must have N+1 entries')
    else:
      self.missing.append('titles')
      self._titles, self._title_off = b'', np.zeros(self.N + 1, np.int64)
    self._title_u8 = np.frombuffer(self._titles, dtype=np.uint8)
    self._titles_joinable = len(self._titles) > 0 and b'\x00' not in self._titles

    # Page views.
    p = os.path.join(data_dir, 'pv')
    if os.path.exists(os.path.join(p, 'pv_ids.npy')):
      self.pv_ids = np.load(os.path.join(p, 'pv_ids.npy')).astype(np.int64)
      self.pv_counts = np.load(os.path.join(p, 'pv_counts.npy')).astype(np.int64)
      if len(self.pv_ids) != len(self.pv_counts):
        raise ValueError('pv_ids and pv_counts differ in length')
      if len(self.pv_ids) > 1 and not np.all(np.diff(self.pv_ids) > 0):
        raise ValueError('pv_ids.npy must be sorted ascending and unique')
    else:
      self.missing.append('pv')
      self.pv_ids = np.zeros(0, np.int64)
      self.pv_counts = np.zeros(0, np.int64)
    self.pv = self._lookup(self.pv_ids, self.pv_counts, self.doc_ids, 0)
    if self.missing:
      log.warning('doc table %s: missing %s', data_dir, ', '.join(self.missing))

  def build_row_lookup(self):
    """Build `row_of` (if the id range allows). The engine calls this after
    loading the term dictionaries, so it does not add to their load peak."""
    if self.row_of is None and 0 <= self.max_id < ROW_LUT_MAX_ID and self.N < 2 ** 31:
      row_of = np.full(self.max_id + 1, -1, dtype=np.int32)
      row_of[self.doc_ids] = np.arange(self.N, dtype=np.int32)
      self.row_of = row_of

  @staticmethod
  def _lookup(keys, values, ids, default):
    """values[keys == id] for each id (keys sorted), `default` where absent."""
    ids = np.asarray(ids, dtype=np.int64)
    out = np.full(len(ids), default, dtype=values.dtype)
    if len(keys) == 0 or len(ids) == 0:
      return out
    pos = np.searchsorted(keys, ids)
    pos[pos == len(keys)] = 0
    hit = keys[pos] == ids
    out[hit] = values[pos[hit]]
    return out

  def rows(self, ids, sorted_ids=False):
    """Row of each id (int64), -1 where the id is not an article.
    sorted_ids=True promises ids ascending (posting lists), so only the last
    id needs a range check."""
    ids = np.asarray(ids, dtype=np.int64)
    if self.N == 0:
      return np.full(len(ids), -1, np.int64)
    if self.row_of is not None:
      if len(ids) == 0:
        return np.zeros(0, np.int64)
      if sorted_ids:
        in_range = ids[0] >= 0 and ids[-1] <= self.max_id
      else:
        in_range = ids.min() >= 0 and ids.max() <= self.max_id
      if in_range:
        return self.row_of[ids].astype(np.int64)
      out = np.full(len(ids), -1, np.int64)
      ok = (ids >= 0) & (ids <= self.max_id)
      out[ok] = self.row_of[ids[ok]]
      return out
    pos = np.searchsorted(self.doc_ids, ids)
    pos[pos == self.N] = 0
    pos[self.doc_ids[pos] != ids] = -1
    return pos

  def get_pagerank(self, ids):
    return self._lookup(self.doc_ids, self.pagerank, ids, 0)

  def get_pageview(self, ids):
    return self._lookup(self.pv_ids, self.pv_counts, ids, 0)

  def title(self, row):
    return self._titles[self._title_off[row]:self._title_off[row + 1]].decode('utf-8', 'replace')

  def titles(self, rows):
    rows = np.asarray(rows, dtype=np.int64)
    if len(rows) >= 256 and self._titles_joinable:
      out = self._titles_joined(rows)
      if out is not None:
        return out
    s, e = self._title_off[rows].tolist(), self._title_off[rows + 1].tolist()
    t = self._titles
    return [t[a:b].decode('utf-8', 'replace') for a, b in zip(s, e)]

  def _titles_joined(self, rows):
    """titles() for many rows in one decode (~40% faster for search_anchor's
    tens of thousands of results): gather the title bytes with numpy,
    separated by NUL (absent from titles.bin), decode once, split. Used only
    when the decode needs no replacement character: then every title is valid
    UTF-8 on its own (NUL cannot be inside a multi-byte sequence) and the
    result equals the per-title decode. Otherwise None (caller falls back)."""
    s = self._title_off[rows]
    ln1 = self._title_off[rows + 1] - s + 1
    end = np.cumsum(ln1)
    src = np.repeat(s - (end - ln1), ln1)
    src += np.arange(int(end[-1]))
    np.minimum(src, len(self._title_u8) - 1, out=src)  # the last NUL slot may point past the blob
    buf = self._title_u8[src]
    buf[end - 1] = 0
    text = buf.tobytes().decode('utf-8', 'replace')
    if '\ufffd' in text:
      return None
    out = text.split('\x00')
    out.pop()
    return out

  def results(self, rows):
    """[(str_id, title)] for rows, ids as strings as the staff eval expects."""
    rows = np.asarray(rows, dtype=np.int64)
    return list(zip(map(str, self.doc_ids[rows].tolist()), self.titles(rows)))

  def nbytes(self):
    n = self.doc_ids.nbytes + len(self._titles) + self._title_off.nbytes
    if self.row_of is not None:
      n += self.row_of.nbytes
    for a in (self.body_len, self.body_stem_len, self.title_len, self.anchor_len,
              self.body_norm, self.pagerank, self.pv, self.pv_ids, self.pv_counts):
      if a is not None:
        n += a.nbytes
    return n
