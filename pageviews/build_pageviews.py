"""Build the page-views arrays: August 2021 user page views per English Wikipedia page id.

Source: Wikimedia "pageview_complete" monthly dump (user agents only).
Line format (space separated, 6 fields):
  wiki_code title page_id access_method monthly_total daily_counts
  en.wikipedia UBlock_Origin 45422649 desktop 15854 A548B600C555...
- page_id is "null" when unknown. Every mobile-app row has a null id, so app views
  cannot be credited to an article (the course A1 pipeline drops them too).
- Views of a redirect title carry the TARGET's page id (e.g. Korean_alphabet ->
  42538288 = Hangul), and one id appears on many lines (one per title x access
  method), so the totals are summed per id.

Kept lines (the course A1 pipeline, made exact): wiki code == "en.wikipedia", and the
page id and monthly total are both ASCII digit strings. Output (in --out):
  pv_ids.npy     int32, sorted, unique page ids
  pv_counts.npy  int64, summed monthly user views, aligned to pv_ids
  pv_meta.json   source, line counts by fate, totals, top ids, timing

Usage:
  python build_pageviews.py                    # download (resumable) + build into data/pv/
  python build_pageviews.py --input FILE.bz2   # build from a local (possibly partial) file
  python build_pageviews.py --stream           # pipe straight from HTTP, no file on disk
  python build_pageviews.py --upload gs://ir-course-6503-data/final/pv/
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

URL = ('https://dumps.wikimedia.org/other/pageview_complete/monthly/2021/2021-08/'
       'pageviews-202108-user.bz2')
UA = 'ir-course-pageviews/0.1'
PREFIX = b'en.wikipedia '          # field 1 must equal en.wikipedia exactly
DEFAULT_OUT = Path(__file__).resolve().parent.parent / 'data' / 'pv'
CHUNK = 64 << 20                   # bytes of decompressed text per read
COMPACT_EVERY = 16_000_000         # pending (id, count) pairs before a compaction


# ---------------------------------------------------------------- download
def remote_size(url):
  req = urllib.request.Request(url, method='HEAD', headers={'User-Agent': UA})
  with urllib.request.urlopen(req, timeout=60) as r:
    return int(r.headers['Content-Length'])


def download(url, dest, attempts=30):
  """Download url to dest with resume (curl -C -); verify the size."""
  dest = Path(dest)
  size = remote_size(url)
  if dest.exists() and dest.stat().st_size == size:
    print(f'[download] {dest} already complete ({size:,} bytes)', flush=True)
    return dest
  part = dest.with_name(dest.name + '.part')
  dest.parent.mkdir(parents=True, exist_ok=True)
  for i in range(attempts):
    have = part.stat().st_size if part.exists() else 0
    if have == size:
      break
    if have > size:
      raise SystemExit(f'{part} is larger than the remote file ({have} > {size}); delete it')
    print(f'[download] attempt {i + 1}: {have:,} / {size:,} bytes', flush=True)
    subprocess.run(['curl', '-sS', '-L', '-f', '-C', '-', '--retry', '5', '--retry-delay', '5',
                    '-A', UA, '-o', str(part), url])
  have = part.stat().st_size if part.exists() else 0
  if have != size:
    raise SystemExit(f'download incomplete: {have:,} / {size:,} bytes')
  part.rename(dest)
  return dest


# ---------------------------------------------------------------- decompress
def decompressor_cmd():
  """Prefer a parallel bzip2 decompressor; fall back to bzip2; None means Python bz2."""
  for name in ('lbzip2', 'pbzip2', 'bzip2'):
    if shutil.which(name):
      return [name, '-dc']
  return None


class PyBz2Reader:
  """Python bz2 fallback. Handles concatenated streams and, unlike bz2.open, keeps every
  complete block of a truncated file (bz2.open raises and loses the last read's data)."""

  def __init__(self, raw):
    import bz2
    self.bz2, self.raw = bz2, raw
    self.dec = bz2.BZ2Decompressor()
    self.truncated = False

  def read(self, n):
    out = []
    size = 0
    while size < n:
      data = self.raw.read(1 << 20)
      if not data:
        if not self.dec.eof:
          self.truncated = True
        break
      while data:
        if self.dec.eof:                       # next concatenated stream
          self.dec = self.bz2.BZ2Decompressor()
        piece = self.dec.decompress(data)
        out.append(piece)
        size += len(piece)
        data = self.dec.unused_data if self.dec.eof else b''
    return b''.join(out)


class TextSource:
  """File-like stream of decompressed bytes plus a close() that checks for errors."""

  def __init__(self, path=None, url=None):
    self.procs = []
    cmd = decompressor_cmd()
    if url is not None:
      curl = subprocess.Popen(['curl', '-sS', '-L', '-f', '-A', UA, url], stdout=subprocess.PIPE)
      self.procs.append(('curl', curl))
      if cmd is None:
        self.stream = PyBz2Reader(curl.stdout)
      else:
        p = subprocess.Popen(cmd, stdin=curl.stdout, stdout=subprocess.PIPE)
        curl.stdout.close()
        self.procs.append((cmd[0], p))
        self.stream = p.stdout
    elif cmd is None:
      self.stream = PyBz2Reader(open(path, 'rb'))
    else:
      p = subprocess.Popen(cmd + [str(path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
      self.procs.append((cmd[0], p))
      self.stream = p.stdout
    self.tool = cmd[0] if cmd else 'python-bz2'

  def read(self, n):
    return self.stream.read(n)

  def close(self):
    """Return a list of error strings (empty when every stage exited cleanly)."""
    errors = []
    if getattr(self.stream, 'truncated', False):
      errors.append('python-bz2: compressed file ended before the end-of-stream marker')
    for name, p in self.procs:
      err = p.stderr.read().decode(errors='replace').strip() if p.stderr else ''
      rc = p.wait()
      if rc != 0:
        errors.append(f'{name} exited {rc}: {err[-300:]}')
    return errors


# ---------------------------------------------------------------- parse + aggregate
class Aggregator:
  """Sums counts per id with bounded memory: sort + np.add.reduceat compactions."""

  def __init__(self):
    self.ids, self.cnts, self.pending = [], [], 0

  def add(self, ids, cnts):
    self.ids.append(ids)
    self.cnts.append(cnts)
    self.pending += len(ids)
    if self.pending >= COMPACT_EVERY:
      self.compact()

  def compact(self):
    if not self.ids:
      return np.zeros(0, np.int64), np.zeros(0, np.int64)
    ids = np.concatenate(self.ids)
    cnts = np.concatenate(self.cnts)
    order = np.argsort(ids, kind='stable')
    ids, cnts = ids[order], cnts[order]
    if len(ids):
      starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
      ids, cnts = ids[starts], np.add.reduceat(cnts, starts)
    self.ids, self.cnts, self.pending = [ids], [cnts], 0
    return ids, cnts


def parse_lines(lines, stats):
  """lines: complete lines (bytes, no newline). Returns int64 arrays (ids, counts)."""
  ids, cnts = [], []
  for line in lines:
    if not line.startswith(PREFIX):
      if line.startswith(b'en.wikipedia'):    # e.g. a code like en.wikipediaX: A1's regex keeps it
        stats['prefix_only_other_code'] += 1
      continue
    stats['en_lines'] += 1
    f = line.split(b' ')
    if len(f) == 6:
      pid, cnt = f[2], f[4]
    elif len(f) > 6:                          # title with spaces: count fields from the right
      stats['en_nf_gt6'] += 1
      pid, cnt = f[-4], f[-2]
    else:                                     # the "5 columns without page id" known issue
      stats['en_nf_lt6'] += 1
      continue
    if not pid.isdigit():
      stats['drop_null_id' if pid == b'null' else 'drop_bad_id'] += 1
      stats['views_dropped_no_id'] += int(cnt) if cnt.isdigit() else 0
      continue
    if not cnt.isdigit() or len(cnt) > 18 or len(pid) > 18:
      stats['drop_bad_count'] += 1
      continue
    ids.append(int(pid))
    cnts.append(int(cnt))
  stats['en_kept'] += len(ids)
  return np.array(ids, dtype=np.int64), np.array(cnts, dtype=np.int64)


def build(source, allow_truncated=False, progress_every=1 << 30):
  stats = dict.fromkeys(['bytes_out', 'lines', 'en_lines', 'en_kept', 'en_nf_gt6', 'en_nf_lt6',
                         'drop_null_id', 'drop_bad_id', 'drop_bad_count', 'views_dropped_no_id',
                         'prefix_only_other_code', 'dropped_partial_last_line'], 0)
  agg = Aggregator()
  carry = b''
  t0 = time.time()
  next_report = progress_every
  while True:
    buf = source.read(CHUNK)
    if not buf:
      break
    stats['bytes_out'] += len(buf)
    buf = carry + buf
    cut = buf.rfind(b'\n')
    if cut < 0:
      carry = buf
      continue
    carry, body = buf[cut + 1:], buf[:cut]
    stats['lines'] += body.count(b'\n') + 1
    if b'en.wikipedia' in body:              # cheap skip of chunks with no English lines
      agg.add(*parse_lines(body.split(b'\n'), stats))
    if stats['bytes_out'] >= next_report:
      dt = time.time() - t0
      print(f"[parse] {stats['bytes_out'] / 1e9:.1f} GB text, {stats['lines']:,} lines, "
            f"{stats['en_kept']:,} en kept, {stats['bytes_out'] / dt / 1e6:.0f} MB/s", flush=True)
      next_report += progress_every
  errors = source.close()
  if errors:
    msg = '; '.join(errors)
    if not allow_truncated:
      raise SystemExit(f'decompression failed, refusing to write output: {msg}')
    print(f'[warn] tolerated (--allow-truncated): {msg}', flush=True)
  if carry:
    # A complete file ends with a newline, so leftover bytes mean the text stopped mid-line
    # (a truncated input). Its count may be cut short, so drop it.
    if allow_truncated or errors:
      stats['dropped_partial_last_line'] = 1
    else:
      stats['lines'] += 1
      agg.add(*parse_lines([carry], stats))
  ids, cnts = agg.compact()
  stats['seconds'] = round(time.time() - t0, 1)
  return ids, cnts, stats


def save(ids, cnts, stats, out, extra):
  if len(ids):
    assert ids.min() >= 0 and ids.max() < 2**31, (ids.min(), ids.max())
    assert np.all(ids[1:] > ids[:-1])
    assert cnts.min() >= 0
  out = Path(out)
  out.mkdir(parents=True, exist_ok=True)
  for name, arr in (('pv_ids.npy', ids.astype(np.int32)), ('pv_counts.npy', cnts.astype(np.int64))):
    tmp = out / (name + '.tmp.npy')
    np.save(tmp, arr)
    os.replace(tmp, out / name)
  top = np.argsort(-cnts, kind='stable')[:20]
  meta = dict(extra, **stats, distinct_ids=int(len(ids)), total_views=int(cnts.sum()),
              max_id=int(ids.max()) if len(ids) else None,
              top20=[[int(ids[i]), int(cnts[i])] for i in top])
  (out / 'pv_meta.json').write_text(json.dumps(meta, indent=1))
  return meta


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('--input', help='local .bz2 file (skips the download)')
  ap.add_argument('--url', default=URL)
  ap.add_argument('--download-to', help='where to keep the downloaded .bz2 (default: <out>/<name>)')
  ap.add_argument('--stream', action='store_true', help='pipe from HTTP; no .bz2 on disk, no resume')
  ap.add_argument('--out', default=str(DEFAULT_OUT))
  ap.add_argument('--allow-truncated', action='store_true',
                  help='accept an input cut mid-stream (for testing on a partial download)')
  ap.add_argument('--delete-input', action='store_true',
                  help='delete the downloaded .bz2 after the arrays are written')
  ap.add_argument('--upload', metavar='GS_PREFIX', help='e.g. gs://ir-course-6503-data/final/pv/')
  a = ap.parse_args()

  t0 = time.time()
  if a.input:
    path, src_desc = Path(a.input), a.input
  elif a.stream:
    path, src_desc = None, a.url
  else:
    dest = Path(a.download_to) if a.download_to else Path(a.out) / a.url.rsplit('/', 1)[1]
    path, src_desc = download(a.url, dest), a.url
  t_dl = time.time() - t0

  source = TextSource(url=a.url) if path is None else TextSource(path=path)
  print(f'[parse] source {src_desc} via {source.tool}', flush=True)
  ids, cnts, stats = build(source, allow_truncated=a.allow_truncated)
  extra = dict(source=src_desc, decompressor=source.tool,
               input_bytes=path.stat().st_size if path else None,
               download_seconds=round(t_dl, 1))
  meta = save(ids, cnts, stats, a.out, extra)
  print(json.dumps({k: v for k, v in meta.items() if k != 'top20'}, indent=1))
  print('top 10:', meta['top20'][:10])
  print(f'[done] wrote {a.out}/pv_ids.npy, pv_counts.npy in {time.time() - t0:.0f} s total')

  if a.delete_input and path is not None and not a.input:
    path.unlink()
    print(f'[done] deleted {path}')
  if a.upload:
    prefix = a.upload.rstrip('/') + '/'
    subprocess.run(['gcloud', 'storage', 'cp', str(Path(a.out) / 'pv_ids.npy'),
                    str(Path(a.out) / 'pv_counts.npy'), prefix], check=True)
    print(f'[done] uploaded to {prefix}')


if __name__ == '__main__':
  main()
