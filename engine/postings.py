"""Posting-index store: compact term dictionary + numpy posting decoder.

An index folder (PLAN.md "Posting indexes") holds `index.pkl`, a pickled staff
`InvertedIndex` with `df` and `posting_locs` (bare file names), plus `*.bin`
files of 6-byte big-endian (doc_id:u4, tf:u2) entries sorted by doc_id.

Unpickled as-is, `posting_locs` costs ~400 bytes per term in Python objects
(dict entry, list, tuple, str, int; plus the `df` and `term_total` Counters),
which is gigabytes for the unfiltered title/anchor vocabularies. So the pickle
is read once and converted into flat numpy arrays (~30-40 bytes per term):

  terms     sorted utf-8 term bytes, concatenated, + int64 offsets
  df        int32
  loc_ptr   int64, term i's locations are loc_file/loc_off[loc_ptr[i]:loc_ptr[i+1]]
  loc_file  int32 index into `files`
  loc_off   int64 byte offset inside that file

and saved under `<cache_dir>/` (keyed by index.pkl size and mtime), so later
startups skip the unpickling. Lookup is a binary search over the sorted terms.

Reads replicate `MultiFileReader.read`: a list that continues past the end of a
.bin file goes on at the next location. The bytes taken from each location are
min(remaining, file_size - offset); for full files that equals the staff
BLOCK_SIZE - offset, and it does not depend on the BLOCK_SIZE the index was
written with.
"""
import json
import logging
import os
import pickle
from bisect import bisect_left

import numpy as np

log = logging.getLogger(__name__)

TUPLE_SIZE = 6
POSTING_DTYPE = np.dtype([('id', '>u4'), ('tf', '>u2')])
_CACHE_VERSION = 1


class _StubIndex:
  """Stands in for `inverted_index_gcp.InvertedIndex` while unpickling, so the
  engine needs neither that module nor google-cloud-storage, whatever module
  path the pickle recorded (`inverted_index_gcp`, `__main__`, ...)."""
  def __setstate__(self, state):
    self.__dict__.update(state)


class _Unpickler(pickle.Unpickler):
  def find_class(self, module, name):
    if name == 'InvertedIndex':
      return _StubIndex
    return super().find_class(module, name)


def load_index_pickle(path):
  with open(path, 'rb') as f:
    return _Unpickler(f).load()


class _TermSeq:
  """Read-only sequence view of the sorted term blob, for bisect."""
  __slots__ = ('blob', 'off')

  def __init__(self, blob, off):
    self.blob, self.off = blob, off

  def __len__(self):
    return len(self.off) - 1

  def __getitem__(self, i):
    return self.blob[self.off[i]:self.off[i + 1]]


def _compact_from_pickle(pkl_path):
  idx = load_index_pickle(pkl_path)
  locs_d = idx.posting_locs
  df_d = idx.df
  terms = sorted((w.encode('utf-8'), w) for w in locs_d if w in df_d and locs_d[w])
  n = len(terms)
  file_ids = {}
  term_off = np.zeros(n + 1, dtype=np.int64)
  df = np.empty(n, dtype=np.int32)
  loc_ptr = np.zeros(n + 1, dtype=np.int64)
  loc_file, loc_off, blob = [], [], []
  pos = 0
  for i, (b, w) in enumerate(terms):
    blob.append(b)
    pos += len(b)
    term_off[i + 1] = pos
    df[i] = df_d[w]
    for f_name, off in locs_d[w]:
      f_name = os.path.basename(f_name)  # tolerate staff-style full paths
      loc_file.append(file_ids.setdefault(f_name, len(file_ids)))
      loc_off.append(off)
    loc_ptr[i + 1] = len(loc_file)
  del idx, locs_d, df_d, terms
  files = [None] * len(file_ids)
  for f_name, j in file_ids.items():
    files[j] = f_name
  return {
    'term_blob': np.frombuffer(b''.join(blob), dtype=np.uint8),
    'term_off': term_off,
    'df': df,
    'loc_ptr': loc_ptr,
    'loc_file': np.asarray(loc_file, dtype=np.int32),
    'loc_off': np.asarray(loc_off, dtype=np.int64),
  }, files


_ARRAYS = ('term_blob', 'term_off', 'df', 'loc_ptr', 'loc_file', 'loc_off')


def _load_compact(index_dir, cache_dir):
  pkl = os.path.join(index_dir, 'index.pkl')
  st = os.stat(pkl)
  key = {'version': _CACHE_VERSION, 'size': st.st_size, 'mtime_ns': st.st_mtime_ns}
  meta_path = os.path.join(cache_dir, 'meta.json') if cache_dir else None
  if meta_path and os.path.exists(meta_path):
    try:
      with open(meta_path) as f:
        meta = json.load(f)
      if meta.get('key') == key:
        arrs = {a: np.load(os.path.join(cache_dir, a + '.npy')) for a in _ARRAYS}
        return arrs, meta['files']
    except Exception as e:  # corrupt cache: rebuild
      log.warning('ignoring term cache %s: %s', cache_dir, e)
  arrs, files = _compact_from_pickle(pkl)
  if cache_dir:
    try:
      os.makedirs(cache_dir, exist_ok=True)
      for a in _ARRAYS:
        np.save(os.path.join(cache_dir, a + '.npy'), arrs[a])
      with open(meta_path + '.tmp', 'w') as f:
        json.dump({'key': key, 'files': files}, f)
      os.replace(meta_path + '.tmp', meta_path)  # meta last: marks cache valid
    except OSError as e:
      log.warning('could not write term cache %s: %s', cache_dir, e)
  return arrs, files


class PostingIndex:
  """One posting-index folder. `postings(term)` -> (doc_ids int64, tf float64)."""

  def __init__(self, index_dir, cache_dir=None):
    self.dir = index_dir
    arrs, files = _load_compact(index_dir, cache_dir)
    self._blob = arrs['term_blob'].tobytes()
    self._term_off = arrs['term_off']
    self._terms = _TermSeq(self._blob, self._term_off)
    self.df_arr = arrs['df']
    self._loc_ptr = arrs['loc_ptr']
    self._loc_file = arrs['loc_file']
    self._loc_off = arrs['loc_off']
    self._files = [os.path.join(index_dir, f) for f in files]
    self._sizes = [-1] * len(files)
    self.n_terms = len(self.df_arr)

  def nbytes(self):
    """Approximate resident bytes of the term dictionary."""
    return (len(self._blob) + self._term_off.nbytes + self.df_arr.nbytes + self._loc_ptr.nbytes
            + self._loc_file.nbytes + self._loc_off.nbytes)

  def _find(self, term):
    b = term.encode('utf-8')
    i = bisect_left(self._terms, b)
    if i < self.n_terms and self._terms[i] == b:
      return i
    return -1

  def __contains__(self, term):
    return self._find(term) >= 0

  def df(self, term):
    i = self._find(term)
    return int(self.df_arr[i]) if i >= 0 else 0

  def _size(self, k):
    """Size of .bin file k (the files do not change while the engine runs)."""
    n = self._sizes[k]
    if n < 0:
      n = self._sizes[k] = os.path.getsize(self._files[k])
    return n

  def read_bytes(self, term, start=0, count=None):
    """Bytes [start, start + count) of `term`'s posting list (default: all;
    clipped to the list). The list's byte i is found as MultiFileReader
    does: location j holds min(rest of the list, file size - offset) bytes."""
    i = self._find(term)
    if i < 0:
      return b''
    total = int(self.df_arr[i]) * TUPLE_SIZE
    end = total if count is None else min(total, start + count)
    if start >= end:
      return b''
    parts, pos, got = [], 0, 0   # pos = list offset where location j starts
    for j in range(self._loc_ptr[i], self._loc_ptr[i + 1]):
      if pos >= end:
        break
      off = int(self._loc_off[j])
      k = int(self._loc_file[j])
      seg = min(total - pos, self._size(k) - off)
      if seg <= 0:
        continue
      a, b = max(start, pos), min(end, pos + seg)
      if a < b:
        with open(self._files[k], 'rb') as f:
          f.seek(off + a - pos)
          parts.append(f.read(b - a))
        got += len(parts[-1])
      pos += seg
    if got != end - start:
      log.warning('%s: posting list of %r is %d bytes short', self.dir, term, end - start - got)
    return b''.join(parts) if len(parts) != 1 else parts[0]

  def _decode(self, term, start, count):
    b = self.read_bytes(term, start * TUPLE_SIZE, None if count is None else count * TUPLE_SIZE)
    return np.frombuffer(b, dtype=POSTING_DTYPE, count=len(b) // TUPLE_SIZE)

  def doc_ids(self, term, start=0, count=None):
    """doc_ids (int64, sorted) of `term`'s posting list, entries
    [start, start + count) (default all); empty if absent."""
    return self._decode(term, start, count)['id'].astype(np.int64)

  def postings(self, term, start=0, count=None):
    """(doc_ids, tf) as int64 / float64 arrays, sorted by doc_id, of entries
    [start, start + count) (default all); empty if absent."""
    a = self._decode(term, start, count)
    return a['id'].astype(np.int64), a['tf'].astype(np.float64)
