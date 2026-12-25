# Wikipedia search engine (IR course final project, 2026–2027)

A search engine over all 6,348,910 articles of English Wikipedia. Offline, a Spark job on Google Dataproc builds inverted indexes and per-article tables. Online, a Flask server on one Compute Engine VM answers queries from those files on its local disk, with no database and no external service.

**Final version (`search`):** held-out quality **0.633** (P@5 0.975, P@10 0.85, F1@30 0.473), measured on 8 training queries kept out of all tuning. Server-side time on the VM is 0.07 s per query; end to end over HTTP it is about 0.4–0.5 s, most of it network.

## How a query is answered
1. **Tokenize** with the course's Assignment 3 tokenizer (regex, lowercasing, English and corpus stopwords). `search` then applies the Porter stemmer.
2. **Score three fields with BM25:** body, title and anchor text (the text of links pointing *to* an article). Each query term's posting list is read from disk and decoded with numpy, and its scores are added into an accumulator.
3. **Build a candidate pool:** the union of the 500 best articles by each field.
4. **Combine signals.** Each pool article gets five scores, each scaled to [0, 1]: body, title and anchor BM25, PageRank (log-scaled), and August 2021 page views (log-scaled). The final score is their weighted sum, with weights tuned on the training queries.
5. **Return** the top 100 as `[[wiki_id, title], ...]`. If nothing matches, `search` retries with the other tokenizer (stemmed vs not), then falls back to the top PageRank articles, so it never returns an empty list.

The other five endpoints implement the methods the assignment fixes:
- `search_body`: TF-IDF cosine similarity on the body, unstemmed.
- `search_title`: every article whose title contains query words, ranked by the number of distinct query words in the title.
- `search_anchor`: the same, on anchor text pointing to the article.
- `get_pagerank` and `get_pageview`: values for a list of ids, in the order given.

## How scores are computed
Notation: $N$ = 6,348,910 articles; $df_t$ = number of articles whose field contains term $t$; $tf_{t,d}$ = occurrences of $t$ in that field of article $d$; $qtf_t$ = occurrences of $t$ in the query. The code is `engine/core.py`; the parameters are `SEARCH_CONFIG` in `engine/config.py`.

### `search`
**1. BM25 per field.** The query is tokenized and stemmed, then scored on the stemmed body, title and anchor indexes, each with its own $k_1$ and $b$:

$$
\mathrm{BM25}_f(q,d)=\sum_{t\in q} qtf_t\cdot\ln\left(1+\frac{N-df_t+0.5}{df_t+0.5}\right)\cdot\frac{tf_{t,d}\,(k_1+1)}{tf_{t,d}+k_1\left(1-b+b\,\frac{|d|_f}{\mathrm{avgdl}_f}\right)}
$$

$|d|_f$ is the length of the field in tokens: the stemmed body, the title, or all anchor text pointing to the article. $\mathrm{avgdl}_f$ is its mean over all $N$ articles.

| Field | $k_1$ | $b$ |
|---|---|---|
| body | 0.9 | 0.5 |
| title | 0.6 | 0.75 |
| anchor | 2.0 | 0.75 |

**2. Candidate pool.** The 500 best articles of each field are united, usually about 1,000 articles. Only these are ranked.

**3. Five signals, each scaled to [0, 1]** for every article in the pool:
- body, title, anchor: $\mathrm{BM25}_f(q,d)\,/\,\max_{d'}\mathrm{BM25}_f(q,d')$, the field score divided by the query's best score in that field;
- PageRank: $\ln(1+pr_d/\overline{pr})\,/\,\ln(1+pr_{\max}/\overline{pr})$, where $\overline{pr}$ is the mean over articles with a PageRank;
- page views: $\ln(1+pv_d)\,/\,\ln(1+pv_{\max})$.

**4. Final score.** $\mathrm{score}(d)=\sum_s w_s\cdot \mathrm{signal}_s(d)$, with the weights tuned on the training queries:

| body | title | anchor | PageRank | page views |
|---|---|---|---|---|
| 1.0 | 0.05 | 0.2 | 0.0 | 1.0 |

The top 100 are returned; ties go to the lower article id. PageRank's tuned weight is 0: it added nothing once page views were in (see Experiments).

**Fallbacks.** If no query term is in any index, the query is retried with the unstemmed indexes. If that also finds nothing (for example a query of only stopwords), the top 100 articles by PageRank are returned, so `search` never returns an empty list.

### `search_body`
TF-IDF cosine similarity on the unstemmed body index:

$$
\cos(q,d)=\frac{\sum_t (qtf_t\cdot idf_t)(tf_{t,d}\cdot idf_t)}{\lVert q\rVert\,\lVert d\rVert},\qquad idf_t=\log_{10}\frac{N}{df_t}
$$

$\lVert d\rVert=\sqrt{\sum_t (tf_{t,d}\cdot idf_t)^2}$ over every term of the article, computed offline (`doc_table/body_norm.npy`). $\lVert q\rVert$ is over the query terms found in the index. The top 100 are returned.

### `search_title` and `search_anchor`
An article's score is the number of distinct query terms in its title, or in the anchor text of links pointing to it. Every article with at least one match is returned, best first; ties go to the lower article id.

### `get_pagerank` and `get_pageview`
A lookup in sorted id arrays, in the order of the ids given; 0 for an unknown id.

### How a posting list is read
1. **Find the term:** a binary search in the term table (`engine_cache/`) gives its $df$ and the file and byte offset of its list.
2. **Read it:** $6 \cdot df$ bytes from the `.bin` file, continuing into the next file when a list spans two.
3. **Decode it** in one numpy call, as big-endian (4-byte id, 2-byte tf) pairs, with no Python loop.
4. **Score it:** a dense id-to-row array maps the ids to rows of the per-article tables, and the term's scores are added into a per-article score array. The array is reused across queries; only the rows a query touched are reset.
5. **In parallel:** lists of more than 262,144 entries are split into chunks, and terms and chunks run on 2 threads.
6. **Top k:** a sampled lower bound on the k-th score drops most candidates, then a partial sort picks the exact top k.

## Repository layout
| Path | What it is |
|---|---|
| `search_frontend.py` | The staff Flask app with its six methods implemented. Loads the engine once at startup and calls it. |
| `engine/` | The search engine (pure Python + numpy). |
| `engine/tokenize.py` | The one tokenizer every component uses (staff regex and stopwords; optional Porter stemming). |
| `engine/postings.py` | Posting-index reader. Converts each `index.pkl` once into compact numpy term tables (`engine_cache/`, ~40 bytes per term instead of ~400 as Python objects) and reads posting lists by file offset. |
| `engine/doctable.py` | Per-article tables as sorted numpy arrays: lengths, TF-IDF norms, titles, PageRank, page views. An id-to-row lookup array maps doc ids to rows. |
| `engine/core.py` | Scoring: BM25, TF-IDF cosine and distinct-term counts; the candidate pool; signal mixing; top-k selection; reading posting lists in parallel. |
| `engine/config.py` | `SEARCH_CONFIG`: the tuned parameters and weights of `search`. |
| `engine/expand.py` | Hook for query expansion (used by the experiments; off in the final version). |
| `build/` | The offline index build. See `build/README_build.md` for stages, decisions and run steps. |
| `build/build_lib.py` | All Spark logic: tokenizing, one-shuffle posting writer, anchor-link dedupe, document lengths, TF-IDF norms, PageRank alignment, validation. |
| `build/build_indexes.ipynb` | The notebook that runs on the Dataproc cluster (generated by `build/make_notebook.py`). `build/executed/` holds the executed copy from the real run. |
| `build/run_local.py`, `build/test_sample.py` | The same pipeline on a 2,000-article sample, checked against an independent count. |
| `pageviews/build_pageviews.py` | Page views per article id from the Wikimedia August 2021 monthly dump. |
| `inverted_index_gcp.py` | The staff index reader/writer, with two fixes: posting locations store bare file names (the original doubled the directory when reading), and term frequencies above 65,535 are capped instead of wrapping around. |
| `eval/` | Evaluation and experiments. |
| `eval/run_eval.py` | Scores an engine over HTTP or in-process with the staff metric functions (`eval/metrics.py`), and logs each version to `eval/results/versions.csv`. |
| `eval/split.json` | The fixed tuning / held-out split of the 30 training queries (22 / 8, seed 6503). |
| `eval/tune.py` | Parameter and weight tuning on the tuning split (see Experiments). |
| `eval/prf_experiment.py`, `eval/rerank_experiment.py` | The query-expansion and reranking experiments. |
| `eval/measure_versions.py`, `eval/report_graphs.py` | Re-measure every major version the same way on the VM and draw the report graphs. |
| `eval/results/` | All logged results, tuning outputs and graphs. |
| `tests/` | pytest suite: engine against hand-computed scores on a synthetic corpus, Flask endpoints, the build sample, the speed code paths, and the tuner. `tests/golden.py` checks that an engine change leaves all outputs identical; `tests/bench.py` times the engine. |
| `tools/make_small_index.py` | A small body index holding only the training-query terms, for early development. |
| `deploy/` | GCP deployment. `run_frontend_in_gcp.sh` and `startup_script_gcp.sh` are the staff scripts with the project filled in. `deploy.sh` and `vm_startup.sh` are what the final VM uses (below). |
| `ir_project_skeleton/` | The staff files, unchanged, as a reference copy. |

## Index data
Everything the engine reads is in one folder per index, in the Google Storage bucket `gs://ir-course-6503-index` and on the VM's local disk. 16.1 GiB in all:

| Folder | Contents |
|---|---|
| `body/` | Unstemmed body index (words in at least 3 articles), for `search_body`. 5.06M terms, 1.10B postings. |
| `body_stem/` | Stemmed body index (stems in at least 3 articles), for `search`. 4.72M terms, 1.02B postings. |
| `title/`, `title_stem/` | Title indexes, unstemmed and stemmed. 1.77M / 1.66M terms. |
| `anchor/`, `anchor_stem/` | Anchor-text indexes, keyed by the link's target article. 2.45M / 2.25M terms, 157M / 156M postings. |
| `doc_table/` | Per-article numpy arrays aligned to the sorted `doc_ids.npy`: body and title lengths, anchor-text length, TF-IDF body norms, PageRank, and titles (one UTF-8 blob plus offsets). |
| `pv/` | Page views: sorted article ids and their August 2021 view counts. |
| `pr/` | PageRank from the Assignment 3 GraphFrames run: a gzipped CSV of `id,pagerank`. |
| `engine_cache/` | Compact term dictionaries (numpy arrays of terms, document frequencies and posting offsets), one folder per index. The server builds them from each `index.pkl` on first start; the bucket keeps a copy. |

Each index folder holds `index.pkl` (the staff `InvertedIndex`: document frequencies and posting locations), the per-bucket `_posting_locs.pickle` files it was merged from, and `.bin` files of 6-byte entries: a 4-byte doc id and a 2-byte term frequency, big-endian.

**How the build treats anchor text:**
- A link counts once per source page and anchor text.
- Self-links are dropped.
- Links to pages outside the corpus are dropped.

PageRank comes from the Assignment 3 GraphFrames run on the same link graph.

## Running it
- **Python environment:** Python 3.12, `pip install -r requirements.txt`. The VM installs only the server's packages (Flask 2.0.2, Werkzeug 2.3.8, nltk 3.6.3, numpy).
- **Build the indexes:** follow `build/README_build.md`. It creates the cluster and pins three Python packages on every node, then runs the notebook and validates its output. On 1 + 5 n1-standard-4 machines the build took 57 minutes.
- **Run locally:** `IR_DATA_DIR=<data folder> python search_frontend.py`, then `GET http://localhost:8080/search?query=...`.
- **Deploy:** `deploy/deploy.sh create e2-highmem-2` creates the VM with `deploy/vm_startup.sh` as its startup script. That script:
  - installs the packages;
  - copies the index data from the bucket to the local disk once;
  - registers the server as a systemd service, which restarts after a crash or reboot.

  `deploy/deploy.sh push` uploads the code and restarts the service; `smoke` calls all six endpoints. On start the server reads every posting file once, so the operating system keeps them in memory.
- **Evaluate:** `python eval/run_eval.py --url http://<ip>:8080 --version <name>` (add `--endpoint search_body` for the other methods).
- **Tests:** `python -m pytest tests eval/tests`.

## Experiments (details and numbers in the report)
| Version | What changed | Held-out | Tuning |
|---|---|---|---|
| V1 | TF-IDF cosine on the body (`search_body`) | 0.243 | 0.158 |
| V2 | BM25 on body + title + anchor, PageRank and page views, hand-set weights | 0.502 | 0.416 |
| V3 | Weights and BM25 parameters tuned (no stemming) | 0.637 | 0.584 |
| V4 | Stemmed indexes, re-tuned | 0.633 | 0.608 |
| V5 (final) | V4 on the optimized engine: identical results, 0.40 → 0.07 s on the VM | 0.633 | 0.608 |
| E1 | V5 + pseudo-relevance feedback from the top-10 result titles (not adopted) | 0.653 | 0.613 |
| E2 | V5 + reranking by query-title embedding similarity, bge-small-en-v1.5 (not adopted) | 0.615 | 0.611 |

**How settings were chosen:**
- Every setting was chosen on the 22 tuning queries only. The 8 held-out queries were used only to report.
- `eval/tune.py` tunes greedily: each parameter in turn, with the weights re-tuned by coordinate ascent for every value tried, repeated until a full pass changes nothing.
- The candidate pool does not depend on the weights, so each pool is computed once and re-ranked for every weight setting.

**Speed work:** the optimizations changed timing only. `tests/golden.py` confirms every output is bit-for-bit identical.

The graphs are `eval/results/report_quality.png` and `eval/results/report_time.png`.
