"""The two report graphs from eval/results/versions.csv.

  quality_per_version.png: mean quality per engine version
  time_per_version.png:    mean retrieval time per engine version (1 s target line)

Held-out ("test") and tuning ("train") are separate lines. Versions are in the
order they were first logged. Only versions of the `search` endpoint are
plotted by default (names ending in -search_body etc. are skipped); pass
--all to include them.

Usage (from final_project/): ../.venv/bin/python eval/plot_versions.py
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

FP = Path(__file__).resolve().parents[1]
RESULTS = FP / 'eval' / 'results'
FIXED = ('-search_body', '-search_title', '-search_anchor')

TEXT, TEXT2, GRID = '#191919', '#666666', '#e5e5e5'
SERIES = [('test', 'held-out', '#257de0'), ('train', 'tuning', '#f47230')]


def per_version(df):
  order = df.groupby('version')['timestamp'].min().sort_values().index
  g = df.groupby(['version', 'split']).agg(quality=('quality', 'mean'),
                                          seconds=('seconds', 'mean'),
                                          max_seconds=('seconds', 'max'),
                                          n=('query', 'count')).reset_index()
  return order, g


def plot(order, g, col, ylabel, title, path, ref=None):
  x = list(range(len(order)))
  fig, ax = plt.subplots(figsize=(max(6.4, 0.9 * len(order) + 3), 4.2), dpi=150)
  ends = []
  for split, label, color in SERIES:
    s = g[g.split == split].set_index('version').reindex(order)[col]
    if s.notna().any():
      ax.plot(x, s.values, color=color, lw=2, marker='o', ms=8,
              mec='white', mew=2, label=label, zorder=3)
      last = s.last_valid_index()
      ends.append((order.get_loc(last), s[last]))
  # End-value labels; nudge apart when the two ends nearly coincide.
  top = max(v for _, v in ends) or 1
  close = len(ends) == 2 and ends[0][0] == ends[1][0] and \
      abs(ends[0][1] - ends[1][1]) < 0.06 * top
  hi = max(range(len(ends)), key=lambda k: ends[k][1])   # first max on ties
  for k, (xi, v) in enumerate(ends):
    dy = (6 if k == hi else -6) if close else 0
    ax.annotate(f'{v:.3f}' if col == 'quality' else f'{v:.2f} s', (xi, v),
                xytext=(9, dy), textcoords='offset points', va='center',
                fontsize=9, color=TEXT)
  if ref is not None:
    ax.axhline(ref[0], color=TEXT2, lw=1, ls='--', zorder=1)
    ax.annotate(ref[1], (len(order) - 0.5 + 0.6, ref[0]), xytext=(-2, 4),
                textcoords='offset points', ha='right', fontsize=8, color=TEXT2)
  ax.set_xticks(x)
  ax.set_xticklabels(order, rotation=30, ha='right', fontsize=8, color=TEXT)
  ax.set_xlim(-0.5, len(order) - 0.5 + 0.6)
  ax.set_ylim(bottom=0)
  if col == 'quality':
    ax.set_ylim(top=max(0.1, g[col].max() * 1.15))
  else:
    ax.set_ylim(top=max(ref[0] * 1.2 if ref else 0, g[col].max() * 1.15))
  ax.set_ylabel(ylabel, color=TEXT)
  ax.set_title(title, loc='left', color=TEXT, fontsize=11)
  ax.grid(axis='y', color=GRID, lw=0.8)
  ax.set_axisbelow(True)
  for side in ('top', 'right'):
    ax.spines[side].set_visible(False)
  for side in ('left', 'bottom'):
    ax.spines[side].set_color(GRID)
  ax.tick_params(colors=TEXT2, length=0)
  ax.legend(frameon=False, fontsize=9, loc='best')
  fig.tight_layout()
  fig.savefig(path)
  plt.close(fig)


def main(argv=None):
  ap = argparse.ArgumentParser()
  ap.add_argument('--csv', type=Path, default=RESULTS / 'versions.csv')
  ap.add_argument('--out', type=Path, default=RESULTS)
  ap.add_argument('--all', action='store_true', help='include fixed-endpoint runs')
  args = ap.parse_args(argv)
  df = pd.read_csv(args.csv)
  if not args.all:
    df = df[~df.version.str.endswith(FIXED)]
  if df.empty:
    raise SystemExit('no rows to plot')
  order, g = per_version(df)
  args.out.mkdir(parents=True, exist_ok=True)
  plot(order, g, 'quality', 'mean quality (P@5, F1@30 harmonic mean)',
       'Search quality per engine version', args.out / 'quality_per_version.png')
  plot(order, g, 'seconds', 'mean seconds per query',
       'Mean retrieval time per engine version', args.out / 'time_per_version.png',
       ref=(1.0, '1 s target'))
  print(g.pivot(index='version', columns='split',
                values=['quality', 'seconds']).reindex(order).round(3))
  print(f'wrote {args.out}/quality_per_version.png, time_per_version.png')


if __name__ == '__main__':
  main()
