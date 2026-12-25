"""The report's two graphs (requirements 7f and 7g): quality and retrieval time
per major engine version.

  ../.venv/bin/python eval/report_graphs.py

Inputs (all in eval/results/):
  vm_versions.csv     every version measured in-process on the VM, the same way
                      (eval/measure_versions.py; warm-up pass first)
  versions.csv        HTTP runs from the Mac to the VM: v01-default (= V2's code
                      and config, before the speed work) and http-V5-fast
  rerank_titles.json  the title-embedding rerank experiment (quality only; it ran
                      on the Mac, the VM has no torch)
Outputs: report_quality.png/.pdf, report_time.png/.pdf, report_versions.csv
(the numbers behind both graphs, for the report's table).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

R = Path(__file__).resolve().parent / 'results'
TEXT, TEXT2, GRID, SURFACE = '#191919', '#666666', '#e5e5e5', '#ffffff'
BLUE, ORANGE = '#257de0', '#f47230'   # validated categorical slots 1 and 2

VERSIONS = [  # (key in vm_versions.csv, label, adopted)
  ('vm-V1-tfidf-body', 'V1\nTF-IDF body\n(search_body)', True),
  ('vm-V2-bm25-signals', 'V2\nBM25 + title,\nanchor, PR, PV', True),
  ('vm-V3-tuned', 'V3\ntuned\nweights, BM25', True),
  ('vm-V4-tuned-stem', 'V4\n+ stemming\n(re-tuned)', True),
  ('vm-V5-fast', 'V5 (final)\n+ speed\noptimizations', True),
  ('vm-E1-title-prf', 'E1\n+ title PRF\nexpansion', False),
  ('rerank', 'E2\n+ title\nembedding rerank', False),
]
HTTP = {'vm-V2-bm25-signals': 'v01-default', 'vm-V5-fast': 'http-V5-fast'}


def load():
  vm = pd.read_csv(R / 'vm_versions.csv')
  http = pd.read_csv(R / 'versions.csv')
  rr = json.load(open(R / 'rerank_titles.json'))['BAAI/bge-small-en-v1.5']['best']
  rows = []
  for key, label, adopted in VERSIONS:
    if key == 'rerank':
      q = {'test': rr['test'], 'train': rr['train']}
      t, h = None, None
    else:
      d = vm[vm.version == key]
      assert len(d) == 30, (key, len(d))
      q = d.groupby('split').quality.mean().to_dict()
      t = d.seconds.mean()
      h = http[http.version == HTTP[key]].seconds.mean() if key in HTTP else None
    rows.append(dict(version=key, label=label, adopted=adopted, quality_heldout=q['test'],
                     quality_tuning=q['train'], vm_seconds=t, http_seconds=h))
  return pd.DataFrame(rows)


def style(ax):
  for s in ('top', 'right', 'left'):
    ax.spines[s].set_visible(False)
  ax.spines['bottom'].set_color(TEXT2)
  ax.tick_params(colors=TEXT2, labelsize=8, length=0)
  ax.yaxis.grid(True, color=GRID, linewidth=0.8)
  ax.set_axisbelow(True)


def bars(ax, x, vals, color, adopted, label):
  out = []
  for xi, v, a in zip(x, vals, adopted):
    if v is None or pd.isna(v):
      continue
    out.append(ax.bar(xi, v, width=0.34, color=color if a else SURFACE, edgecolor=color,
                      linewidth=1.2, hatch=None if a else '////', label=label))
    label = None
    ax.text(xi, v + 0.012 * ax.get_ylim()[1], f'{v:.2f}' if v < 10 else f'{v:.0f}',
            ha='center', va='bottom', fontsize=7, color=TEXT)
  return out


def separator(ax, df, y=0.97):
  n_adopted = int(df.adopted.sum())
  ax.axvline(n_adopted - 0.5, color=TEXT2, linewidth=0.8, linestyle=':')
  ax.text(n_adopted - 0.45, ax.get_ylim()[1] * y, 'experiments,\nnot adopted',
          fontsize=7, color=TEXT2, va='top')


def quality_graph(df):
  fig, ax = plt.subplots(figsize=(8.6, 4.2), dpi=200)
  style(ax)
  ax.set_ylim(0, 0.8)
  x = range(len(df))
  bars(ax, [i - 0.18 for i in x], df.quality_heldout, BLUE, df.adopted, 'held-out (8 queries)')
  bars(ax, [i + 0.18 for i in x], df.quality_tuning, ORANGE, df.adopted, 'tuning (22 queries)')
  separator(ax, df)
  ax.set_xticks(list(x), df.label, fontsize=7.5, color=TEXT)
  ax.set_ylabel('mean quality\n(harmonic mean of P@5 and F1@30)', fontsize=8, color=TEXT2)
  ax.set_title('Retrieval quality per engine version', fontsize=10, color=TEXT, loc='left')
  ax.legend(frameon=False, fontsize=8, loc='upper left', labelcolor=TEXT)
  fig.tight_layout()
  for ext in ('png', 'pdf'):
    fig.savefig(R / f'report_quality.{ext}', facecolor=SURFACE)
  plt.close(fig)


def time_graph(df):
  d = df[df.vm_seconds.notna()].reset_index(drop=True)
  fig, ax = plt.subplots(figsize=(8.6, 4.2), dpi=200)
  style(ax)
  ax.set_ylim(0, 1.1)
  x = list(range(len(d)))
  has_http = d.http_seconds.notna()
  bars(ax, [i - 0.18 if h else i for i, h in zip(x, has_http)], d.vm_seconds, BLUE, d.adopted,
       'server time on the VM (in-process)')
  bars(ax, [i + 0.18 for i in x], d.http_seconds, ORANGE, d.adopted,
       'end to end over HTTP from Israel (incl. ~0.35 s network)')
  ax.axhline(1.0, color=TEXT2, linewidth=1.5, linestyle=(0, (6, 4)))
  ax.text(-0.45, 1.015, '1 s: full efficiency points', ha='left', va='bottom',
          fontsize=7, color=TEXT2)
  separator(ax, d, y=0.86)
  ax.set_xticks(list(x), d.label, fontsize=7.5, color=TEXT)
  ax.set_ylabel('mean seconds per query (30 queries)', fontsize=8, color=TEXT2)
  ax.set_title('Retrieval time per engine version (e2-highmem-2, 2 vCPU)', fontsize=10,
               color=TEXT, loc='left', pad=26)
  ax.legend(frameon=False, fontsize=8, loc='lower left', labelcolor=TEXT,
            bbox_to_anchor=(-0.01, 1.0), ncol=2)
  fig.text(0.01, 0.01, 'HTTP measured for V2 and V5 only. E2 not timed on the VM '
           '(model time 68 ms/query on the Mac, 2 threads).', fontsize=6.5, color=TEXT2)
  fig.tight_layout(rect=(0, 0.03, 1, 1))
  for ext in ('png', 'pdf'):
    fig.savefig(R / f'report_time.{ext}', facecolor=SURFACE)
  plt.close(fig)


def main():
  df = load()
  df.drop(columns='label').to_csv(R / 'report_versions.csv', index=False, float_format='%.4f')
  print(df.drop(columns='label').to_string(index=False, float_format=lambda v: f'{v:.3f}'))
  quality_graph(df)
  time_graph(df)
  print('wrote', R / 'report_quality.png', R / 'report_time.png')


if __name__ == '__main__':
  main()
