# Final project plan

Living document. **Only the main session edits it**; subagents report status in their final message. The rules for all agents are in [CLAUDE.md](CLAUDE.md).

## Key dates
- **Engine live: Wed 2027-01-06 12:00 to Fri 2027-01-08 12:00.** The staff query the public URL during this window.
- Submission date: not stated in the PDF; check Moodle.
- Targets: cluster build (B3) by about 2026-12-30; GCP optimization on 2027-01-03 to 01-05.

## Decisions
| Date | Decision |
|---|---|
| 2026-12-23 | Solo project. The report lists one student. |
| 2026-12-23 | Code lives in this repo under `final_project/`. The user ports it to a new public GitHub repo at the end (gh account eitankrimerIHH). |
| 2026-12-23 | GCP account `eitankri@post.bgu.ac.il`, project `ir-course-6503`. About $47 of credits; **VM budget up to $15 total**. |
| 2026-12-23 | No database on the server. Per-article tables are numpy arrays; posting lists stay in the staff binary format, on the VM's local disk. |
| 2026-12-23 | Reuse the A3 body index and PageRank; build the missing parts in one Spark cluster session. |
| 2026-12-23 | **Scope for `search`:** first BM25 + title/anchor/PageRank/page-view mixing, then stemming, then query expansion. Build and test in parallel to get a working version early. Embedding reranking is decided after those work. |
| 2026-12-23 | **At least 7 of the 30 training queries are held out**, fixed with a seed; tune on the rest. |
| 2026-12-23 | Work runs in parallel subagents with separate folders (see Ownership). |
| 2026-12-24 | **No memo on the query path:** `engine.tokenize.stem` is uncached (17 µs per query); `stem_cached` (lru_cache) is used only by the offline build. Nothing in the server is remembered from one query to the next (the term-dictionary files in `engine_cache/`, the startup prefetch and the reused zeroed score buffers are index data or scratch memory, not results). |
| 2026-12-23 | `inverted_index_gcp.py` fixed: posting locations store bare file names, and tf is capped at 65535 instead of masked. Verified for base_dir `.`, `idx` and `a/b`. |

## Open decisions
- Make `gs://ir-course-6503-index` public: only near submission, and ask the user first.
- Report appendix: decided 2026-12-25, the full listing, as `report/appendix_index_files.pdf` (99 pages) appended after the report on export.

## GCP resources (current state)
| Resource | State |
|---|---|
| Static IP `ir-course-6503-ip` | **34.172.115.144** (reserved 2026-12-23) |
| Firewall rule `default-allow-http-8080` | created 2026-12-23 |
| VM `instance-1` (e2-micro) | skeleton test only; deleted 2026-12-24 |
| VM `ir-search` (e2-highmem-2, 16 GB, us-central1-c, 50 GB pd-balanced, IP 34.172.115.144) | created 2026-12-24 16:46 (approved); serving test passed. Restart check 2026-12-24 17:25 (approved): after `start` the service answered HTTP 200 within ~45 s with no manual step; deployed code identical to the repo (8 files by md5); smoke 6/6 HTTP 200; `http-V7-restart-check` over HTTP: `search` 0.633 / 0.608, mean 0.46 / 0.51 s, max 0.70 s; `search_body` 0.243 / 0.158; `search_title` mean ~1.0 s; `search_anchor` mean 1.9–2.9 s, max 8.1 s ("Ballet origins France Russia", 107k results, all returned as the spec requires). **Stopped** 17:29. Staff check 2026-12-24 17:31 (approved): the staff notebook's query and metric cells and its test cell (cells 8–11), run unchanged apart from `url`, scored held-out 0.633 / tuning 0.608, 30/30 answered, mean 0.47 / 0.50 s; headless Chromium rendered `/search` and `/search_body` as JSON. Stopped again. Start with `deploy/deploy.sh start` (the service comes back by itself). |
| `gs://ir-course-6503-data/final/` | complete layout, 15.3 GiB (B3 + B4 body + pv) |
| `gs://ir-course-6503-index` (us-central1, Standard, uniform access) | created 2026-12-24 (approved) for the report: `final/*` at its root + `pr/` + `engine_cache/` (copied from the VM 2026-12-25, 42 files, 696 MiB); 8,572 files, 16.06 GiB. **Private**; make public only near submission, after asking. Listing: `eval/results/bucket_listing.txt`. |
| Dataproc cluster | none (`ir-cluster` ran B3 on 2026-12-24 15:38–16:45, deleted) |
| `gs://ir-course-6503-data/postings_gcp/` | A3 body index, 5.92 GiB, `index.pkl` 18 MiB |
| `gs://ir-course-6503-data/pr/` | A3 PageRank CSV (gzip, 6,345,849 rows `id,pagerank`, 6 iterations) |

## Ownership (who edits what)
| Path | Owner |
|---|---|
| `PLAN.md`, `CLAUDE.md`, `inverted_index_gcp.py`, `engine/tokenize.py`, `deploy/` | main session (others: read-only) |
| `build/` | build agent (B1–B2) |
| `pageviews/` | pageviews agent (C1) |
| `eval/`, `tools/` | eval agent (D1, D3) |
| `engine/` (except `tokenize.py`), `search_frontend.py`, `tests/` | engine agent (D2, D4) |
| `data/` (gitignored) | everyone, each under their own subfolder named below |

## Data formats (the shared interface)
All builders write to this layout and the engine reads it. The bucket prefix is `gs://ir-course-6503-data/final/`, and locally it lives under one data dir (env `IR_DATA_DIR`). Sample outputs from the 2,000-article A2 corpus go to `data/sample/` in the same layout.

### Posting indexes
Each is a folder holding `index.pkl` (a staff `InvertedIndex` with `df` and `posting_locs`; locations are bare file names) plus `*.bin` files. Entries are `(doc_id, tf)` sorted by doc_id; 6 bytes big-endian, a 4-byte doc_id then a 2-byte tf capped at 65535. Write them with the fixed `inverted_index_gcp.py`.

| Folder | Tokenizer (`engine/tokenize.py`) | doc_id is | tf is | df filter |
|---|---|---|---|---|
| `body/` | `tokenize` | article | count in body | df ≥ 3 (`body_full` stage, 2026-12-24; was the A3 index with df > 50) |
| `title/` | `tokenize` | article | count in title | none |
| `anchor/` | `tokenize` | link **target** (must be an article in the corpus) | count over all anchor text pointing to it | none |
| `body_stem/` | `tokenize_stem` | article | count in body | df ≥ 3 |
| `title_stem/` | `tokenize_stem` | article | count in title | none |
| `anchor_stem/` | `tokenize_stem` | link target | as for `anchor/` | none |

### Per-article tables: `doc_table/`
All arrays are aligned to `doc_ids.npy`: position i in every array is the same article. Save with `np.save`.

| File | dtype | Meaning |
|---|---|---|
| `doc_ids.npy` | int32 | all article ids in the corpus, sorted ascending (expect 6,348,910) |
| `body_len.npy` | int32 | number of `tokenize` tokens in the body |
| `body_norm.npy` | float32 | sqrt(Σ_t (tf·idf_t)²) over **all** `tokenize` body terms, idf_t = log10(N/df_t), df from the full (unfiltered) count, N = len(doc_ids) |
| `body_stem_len.npy` | int32 | number of `tokenize_stem` tokens in the body |
| `title_len.npy` | int32 | number of `tokenize` tokens in the title |
| `anchor_len.npy` | int32 | number of `tokenize` anchor tokens pointing to the article |
| `titles.bin` + `title_offsets.npy` | utf-8 bytes + int64 (length N+1) | title i = `titles.bin[off[i]:off[i+1]]` |
| `pagerank.npy` | float32 | A3 PageRank; 0 if missing |

### Page views: `pv/`
`pv_ids.npy` (int32, sorted, unique) and `pv_counts.npy` (int64): August 2021 user views summed per article id. These are **not** aligned to `doc_ids`; the engine aligns them at startup with `np.searchsorted`.

### Evaluation log: `eval/results/versions.csv`
One row per (version, query): `version, timestamp, split, query, n_returned, p5, p10, f1_30, quality, seconds`. Version names say what changed, for example `v03-bm25-k1.2-b0.75`.

## Tracks
Status: `[ ]` todo, `[~]` in progress, `[x]` done.

### A. Deployment
- [x] A1 Skeleton test (2026-12-23): all six endpoints return HTTP 200 `[]` at http://34.172.115.144:8080 from outside. The round trip from Israel is ~0.34 s with no work, so that network time is part of every measured query. VM stopped. Note: the skeleton runs Flask with `debug=True` (Werkzeug debugger on a public port); turn it off for A2.
- [ ] A2 Real deployment: larger VM, data on local disk, server restarts after reboot, debug off.
  - Scripts (2026-12-24): `deploy/deploy.sh` (`create [type]`, `push`, `smoke`, `status`, `start`, `stop`) and `deploy/vm_startup.sh` (startup script: venv, one-time `gcloud storage rsync` of `final/` to `~/data`, systemd unit `ir-search` with `IR_DATA_DIR`, `IR_PREFETCH=1`, restart always). New VM `ir-search` in us-central1-c, debian-12, 50 GB pd-balanced, reusing the static IP and firewall rule, so `instance-1` was deleted first.
  - **First deployment (2026-12-24):** startup script ran in ~2 min. All 8,216 data files match the bucket MD5s. First service start built `engine_cache/`; the process holds ~1.3 GB RSS. Smoke test: all six endpoints HTTP 200 from outside.
  - **Speed problem:** over HTTP from Israel, `search` averages 0.87–0.93 s (max 1.3 s) against ~0.34 s of network round trip. In-process on the VM it averages 0.43 s (body 0.19, anchor 0.09, title 0.04, ~0.11 overhead: dense 6.35M-row accumulators, searchsorted id→row). The Mac takes 0.08 s. The VM CPU is a 2-vCPU Xeon @ 2.2 GHz.
  - **Speed fix (engine agent, 2026-12-24; results identical, `tests/golden.py check`: 1,052 outputs, 0 differences):** id→row lookup array (int32, max id 68,380,237, 261 MiB), reused accumulators that track touched rows, exact top-k with a sampled bound, threaded posting-list jobs (`IR_THREADS`, default 2), one-pass title decoding. Mac: `search` 75 → 12 ms mean. **VM in-process** (`tests/bench.py full`): `search` 66 ms mean / 160 ms max with 2 threads (1 thread 78 / 179, serial 88 / 243); search_body 35 ms, search_title 6 ms, search_anchor 55 ms. RSS ~1.5 GB.
  - **VM over HTTP from Israel (`v03-tuned-stem-fast`, 2026-12-24):** `search` mean 0.41 s, max 0.51 s; quality identical to local (held-out 0.633, tuning 0.608). A bare request round trip is 0.34–0.39 s, so the server adds ~0.05 s. `search_body` 0.38 s. VM stopped afterwards.

### B. Offline build (Spark)
- [x] B1 Build pipeline (2026-12-23): `build/build_lib.py` + `build/build_indexes.ipynb` (generated by `build/make_notebook.py`; edit that, then regenerate). Stages, each resumable with `RUN_*` flags: titles, anchor, body_stats, body_stem, body_norm, pagerank. Run steps in `build/README_build.md`.
  - **Anchor rules:** self-links dropped; a page's repeated (target, text) link counts once; empty text and targets outside the corpus dropped.
  - **Duplicate article ids:** the notebook stops with an error.
- [x] B2 Local test on the A2 sample: `data/sample/`.
  - **Postings:** every posting list matches an independent count (`build/test_sample.py`).
  - **Norms:** within 6e-8 of an independent recompute.
  - **Notebook:** runs locally, including a resume, and gives identical output.
  - **Environment:** checked under Python 3.8 + nltk 3.6.3.
  - **Estimate:** ~1.5 h on 1+4 n1-standard-4 (range 1.2–2 h), ~$2–2.5. pd-balanced worker disks are suggested (pd-standard 100 GB is ~12 MiB/s).
- [x] B3 Cluster run (2026-12-24, 1 + 5 n1-standard-4, stages 57 min, cluster up ~1h10m; deleted). Executed notebook: `build/executed/build_indexes.ipynb`. Validation OK. Outputs in `gs://ir-course-6503-data/final/`, 14.8 GiB in all:
  - **Image packages:** the Dataproc 2.0 image now ships nltk 3.6.4 with regex 2021.4.4 (`import nltk` fails) and google-cloud-storage 1.35.1 (no `Blob.open`). `check_environment` caught both before any output. Fixed by pip-installing `nltk==3.6.3 regex==2021.8.3 google-cloud-storage==1.43.0` on all six nodes (step added to `build/README_build.md`).
  - | folder | terms | postings | size | stage time |
    |---|---|---|---|---|
    | `title/` | 1,774,265 | 16.0M | 199 MiB | 42 s |
    | `title_stem/` | 1,663,241 | 16.0M | 192 MiB | 38 s |
    | `anchor/` | 2,451,312 | 157.3M | 1,057 MiB | 307 s |
    | `anchor_stem/` | 2,249,288 | 155.8M | 1,033 MiB | 295 s |
    | `body_stem/` (df ≥ 3) | 4,722,497 | 1,022.5M | 6,151 MiB | 941 s |
    | `body/` (`body_full`, df ≥ 3; replaced the A3 copy) | 5,055,153 | 1,095.9M | 6,597 MiB | 1,939 s |
    | `doc_table/` | 6,348,910 rows | | 338 MiB | |
  - **Doc table:** body_len mean 319.5 (1,772 empty bodies); title_len mean 2.53; anchor_len mean 63.6 (489,661 articles with no anchor text; 5,865,503 link targets); pagerank: 73 CSV ids not in the corpus dropped, 3,134 articles without PageRank get 0.
  - **Stonehenge (27633):** body_len 5,196, body_norm 716.4, anchor tf 770 (df 52), title df 48, body_stem tf 164 (df 1,706), pagerank 47.52.

- [x] B4 `search_body` fix (2026-12-24, approved): `body_full` stage (unstemmed, df ≥ 3) via `build/build_body_full.ipynb` on 1 + 5 workers, cluster up ~45 min (~$1), deleted. Validation OK; 5,055,153 terms, 1.096B postings. Compared on the VM with the A3 index: all 495,515 A3 terms present with equal df; **238 A3 posting lists were truncated** and are complete now. Published as `final/body/` (bucket: old copy deleted, `body_full/` moved; the original A3 index stays in `postings_gcp/`; `final/` is now 15.3 GiB). VM updated and redeployed with the uncached-stem code: "oumuamua" now returns ʻOumuamua first in `search_body`; training-query quality unchanged for `search` (0.633 / 0.608) and `search_body` (0.243 / 0.158); `http-V6-bodyfix-run2` mean 0.44 s; server RSS 1.96 GB. The Mac's `data/full/body/` is still the old A3 copy.

### C. Page views
- [x] C1 Page views (2026-12-23): `pageviews/build_pageviews.py` → `gs://ir-course-6503-data/final/pv/` (`pv_ids.npy`, `pv_counts.npy`, `pv_meta.json`; 123 MiB).
  - **Size:** 10,771,932 ids, 7,260,808,760 views.
  - **Verified:** identical to an independent run of the A1 pipeline on every id, and to all 34 reference values in the A1 notebook (Main Page 181,126,232; Stonehenge 145,546).
  - **What the ids include:** non-article pages (aligned away by the engine), and redirect views, which are credited to the target id.
  - **What's excluded:** mobile-app views (their ids are null in the dump; 3.1% of views). Mention this in the report.
  - **Rerun:** ~19 min download + ~4 min processing (`--out data/pv --delete-input`).

### D. Engine and evaluation
- [x] D1 Evaluation harness (2026-12-23): `eval/run_eval.py` runs in HTTP mode (`--url --endpoint --version [--replace]`) or in-process (`evaluate(fn, ...)`, `--callable`); `eval/plot_versions.py` makes the report graphs; 8 pytest tests pass. Split in `eval/split.json`: seed 6503, **8 held out**, 22 tuning. None of the held-out queries contains "history" or "first". Version names are unique; `--replace` overwrites a version.
- [x] D2 + D4 Engine (2026-12-23): `engine/` (postings, doctable, core, config, expand) + `search_frontend.py`; 99 tests pass, 1 skipped (`body/` not in `data/sample/`). On the real A3 lists with a synthetic doc table, on the Mac: `search` mean 70 ms, max 137 ms; peak RSS ~1 GB. Details:
  - **Tuning:** `search` ranks a pool (the top 500 by body, title and anchor, which doesn't depend on the weights), so `eng.candidates(q, cfg)` + `eng.rank_candidates(c, weights)` tunes without re-reading posting lists.
  - **Normalization:** every signal is scaled to [0, 1].
  - **Ties:** broken by doc id ascending.
  - **Never empty:** `search` falls back to the other tokenizer, then to top PageRank, so it never returns `[]`.
  - **Term dictionaries:** stored compactly in `<data>/engine_cache/`. Build it once before serving, because the unpickle step is ~445 B/term (a 5M-term anchor pickle is ~2.2 GB of RAM).
  - **Deploy:** copy `engine/` next to `search_frontend.py` on the VM and set `IR_DATA_DIR`. `debug=False` is set in `__main__` (main session, 2026-12-23).
  - **Tests:** Flask 2.0.2's `test_client` is broken with Werkzeug 2.3.8, so tests use Werkzeug's `Client`.
  - **VM sizing:** e2-standard-2 (8 GB) is the minimum; e2-highmem-2 (16 GB) keeps more posting files in page cache.
  - **Open point:** stemmed title/anchor BM25 use the unstemmed lengths (no `*_stem_len` arrays).
- [x] D3 Small index (2026-12-23): `tools/make_small_index.py` → `data/small/body/` (105 terms, all found; 13.1M postings, 75 MB fetched in 11 s; byte-identical to the bucket). Heaviest queries: "Viking exploration North America" 1.34M postings ("north" 888k), "Great Fire of London 1666" 1.23M. Lightest: "Impressionism Monet Renoir" 6.6k.
- Note: the staff tester records an **empty `[]` result as a failure** (`zip(*[])` raises), so `search` should avoid returning `[]`.
- [x] D5 Run on the full data (2026-12-24). `data/full/` on the Mac: all 8,216 files verified by MD5 (`pv/` copied from `data/pv`). macOS blocks `gcloud-crc32c`, so sliced downloads silently skipped 15 large files; re-fetched with `CLOUDSDK_STORAGE_SLICED_OBJECT_DOWNLOAD_THRESHOLD=0`. First load 25.5 s / 4.3 GB peak (builds `engine_cache/`); cached load 0.9 s, ~1.1 GB.
  - **Baseline `v01-default` (SEARCH_CONFIG, untuned):** held-out quality 0.502 (P@5 0.825, F1@30 0.369), tuning 0.416. Same numbers in-process on the Mac and over HTTP on the VM. `search_body` (`v01-tfidf-search_body`): held-out 0.243, tuning 0.158. Versions named `local-…` are in-process on the Mac (no network); the others are HTTP to the VM from Israel.
- [ ] D6 Tuning, stemming, query expansion; then decide on reranking.
  - `eval/tune.py` (2026-12-24): memoized candidate pools per pool config; weights by coordinate ascent on the tuning split (body fixed at 1.0, grid 0–3); pool keys greedy in order stem, k1, b, title_mode, anchor_mode, anchor_b (+ `--expand`). Held-out scores are printed but never used to choose. Empty pools use `search`'s fallback, so every reported score equals what `search` returns (`tests/test_tune.py`, 3 tests). Writes `eval/results/tune_<name>.json` (best overrides, ablation, all trials). Greedy passes repeat until nothing changes (`--passes`, default 3).
  - **t01** (one pass, 2026-12-24): stem off, k1 0.9, b 0.5, weights body 1 / title 0 / anchor 0.3 / pagerank 0.2 / pageview 0.75 → tuning 0.584, held-out 0.637 (`local-v02-tuned-nostem`).
  - **t02** (three passes; adds anchor/title k1, b, pool size): **stem on**, k1 0.9, b 0.5, title BM25 k1 0.6 b 0.75, anchor BM25 k1 2.0 b 0.75, pool 500, weights body 1 / title 0.05 / anchor 0.2 / pagerank 0 / pageview 1 → tuning **0.609**, held-out 0.634 (P@5 0.975, F1@30 0.473) (`local-v03-tuned-stem`). **Now SEARCH_CONFIG** (chosen by the tuning split; commit 9ece934). Same config with stem off: 0.593 / 0.631.
  - Stable across runs: k1 0.9, b 0.5; page views are the strongest extra signal (removing them: 0.609 → 0.491 tuning); PageRank adds ~nothing once page views are in.
  - **Query expansion, title PRF** (`eval/prf_experiment.py`: words found in ≥ 2 of the top-10 result titles, at most 3, weight w): on t01 +0.002 tuning / +0.005 held-out; on t02 (w 0.35) +0.004 / +0.019. About half the added words are morphological variants (stemming covers them), the rest often noise ("list", "film", "game"). Costs a second search per query. Not adopted for now.
  - **Reranking with title embeddings** (`eval/rerank_experiment.py`, 2026-12-24; packages in the `exp` dependency group, not on the VM): top 100 of v03, reorder the top N by (1−λ)·score/max + λ·sim(query, title), (N, λ) chosen on the tuning split. all-MiniLM-L6-v2 and the ms-marco MiniLM cross-encoder: best λ = 0 (any λ > 0 hurts). bge-small-en-v1.5: N 30, λ 0.3 → tuning 0.611 (+0.003), held-out 0.615 (−0.019). Model order alone: tuning 0.45–0.49 vs 0.608. Model time 36–68 ms per query on the Mac at 2 threads (~5× on the VM). **Not adopted.** Titles are the only text available outside the parquet; body-text embeddings would need the corpus and an offline embedding pass over 6.35M articles.

### E. Deliverables
- [x] E1 `README.md` (2026-12-24): for graders; layout, data, how a query is answered, run/deploy, experiments table. Scoring formulas section added 2026-12-25.
- [x] Public repo (2026-12-25): https://github.com/EthanKrimer/IR_BGU_eitan_dekel_project, one fresh commit 8728bf0 of everything in `final_project/` at the root (author EthanKrimer, GitHub noreply email). Later changes need porting again (the GitLab repo stays the working copy).
- [ ] E2 Report. Graphs done (2026-12-24): `eval/report_graphs.py` → `eval/results/report_quality.png/.pdf`, `report_time.png/.pdf`, numbers in `report_versions.csv`. Every major version re-measured the same way in-process on the VM by `eval/measure_versions.py` (old engine = commit 3511b7d; warm-up pass first) → `eval/results/vm_versions.csv`; HTTP for V2 (0.92 s) and V5 (0.46 s; one network spike of 1.5 s in that run). Draft written 2026-12-24 as a Claude doc (https://claude.ai/artifact/4VK32h5iCG36XHsuvFsawz): submission details, engine flow diagram, index data + appendix, experiments with both graphs, qualitative analysis (good: "Ancient Egypt pyramids pharaohs" 0.750; poor: "Steam locomotive transportation history" 0.410, vocabulary mismatch), key findings. Still needed: student ID + email, GitHub link (user), make the bucket public; export with font 12 / line spacing 1.5, max 6 pages.
- [ ] E3 Slides (3–5). Draft deck of 5 slides, 2026-12-24 (https://claude.ai/artifact/ESueSfbfxCznK5itkwkydt); cover needs the student name and ID.

## Dependencies
- B3 needs B2. D5 needs B3 and C1. A2 needs D5. E2's graphs need D1's log.
