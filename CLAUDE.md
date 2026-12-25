# CLAUDE.md: final project (Wikipedia search engine)

A Flask search engine over all of English Wikipedia (6,348,910 articles), served from a GCP VM. The spec is `IR final project 2026-2027.pdf`. The plan, decisions, **data formats** and **folder ownership** are in [PLAN.md](PLAN.md): read it before starting any task. Only the main session edits PLAN.md; a subagent edits only the folders it owns and reports status, decisions and problems in its final message.

## Layout
- `ir_project_skeleton/`: staff files exactly as provided. **Never edit**; this folder is the reference copy.
- `search_frontend.py`: our engine. Implement the six methods between `# BEGIN SOLUTION` and `# END SOLUTION`; keep the routes, signatures and docstrings.
- `inverted_index_gcp.py`: staff index reader and writer (PROJECT_ID set).
- `deploy/`: staff deploy scripts with the project and user filled in.

## Hard requirements (from the PDF)
- Every query finishes in under 35 s. `search` should average **under 1 s**; that earns all 7 efficiency points.
- **No caching of results.** Loading indexes and tables into memory at startup is fine.
- **No external services at query time**: no hosted DB, API or remote model. Local packages and models on the VM are allowed.
- Quality is the mean over queries of the harmonic mean of P@5 and F1@30. The minimum to pass is P@10 > 0.1.
- `search` and `search_body` return up to 100 `(wiki_id, title)` pairs. `search_title` and `search_anchor` return **all** matches.
- **Return wiki IDs as strings.** `queries_train.json` holds string IDs and the staff evaluation compares them as-is, so int IDs score 0.

## Rules for the five fixed methods
These must use the staff tokenizer from Assignment 3, lowercased, with **no stemming**:
```python
RE_WORD = re.compile(r"""[\#\@\w](['\-]?\w){2,24}""", re.UNICODE)
english_stopwords = frozenset(stopwords.words('english'))
corpus_stopwords = ["category", "references", "also", "external", "links",
                    "may", "first", "see", "history", "people", "one", "two",
                    "part", "thumb", "including", "second", "following",
                    "many", "however", "would", "became"]
```
- `search_body`: TF-IDF with cosine similarity, body only.
- `search_title`: rank by the number of **distinct** query words in the title.
- `search_anchor`: rank by the number of **distinct** query words in anchor text **pointing to** the page.
- `get_pagerank` and `get_pageview`: return values in the order of the IDs given; 0 for unknown IDs.

`search` may use any technique (stemming, BM25, signal mixing, query expansion, reranking).

## Known pitfalls
- The staff `inverted_index_gcp.py` stored posting locations that included `base_dir` and wrapped tf above 65535. Our copy in this folder fixes both. Always use our copy, never the one in `ir_project_skeleton/`.
- Use `engine/tokenize.py` for all tokenizing; never re-declare the regex or stopwords elsewhere.
- `final/body/` is our own unstemmed body index (df ≥ 3, built 2026-12-24). The older A3 body index (`gs://ir-course-6503-data/postings_gcp/`) has 495,515 words, drops words found in 50 or fewer articles, and has 238 truncated posting lists; do not use it. Its locations are bare names, so read it with `base_dir='postings_gcp'`. It has no doc lengths or norms.
- "history" and "first" are staff stopwords but appear in training queries. The fixed methods must drop them; `search` may keep them.
- Posting entries are 6 bytes: a 4-byte doc_id and a 2-byte tf, big-endian. Decode with numpy, not a Python loop, or long lists blow the 1 s budget.
- Six million Python dict entries take hundreds of MB. Store per-article tables as sorted numpy arrays (ids + values, looked up with `np.searchsorted`).

## GCP
- Account `eitankri@post.bgu.ac.il`, project `ir-course-6503`, region us-central1. Credits are limited (~$47 left on 2026-12-23).
- `gs://ir-course-6503-data` holds the 60 corpus parquet files, `graphframes.sh`, `postings_gcp/` and `pr/`. It must contain no new files at the root, because the A3-style bucket listing treats root blobs as parquet input.
- **Ask the user before creating anything that costs money** (clusters, VMs, buckets) **or making anything public.** Delete clusters after each run, and stop VMs when idle.
- Shell `gcloud` commands fail non-interactively when the login expires. Then ask the user to run `gcloud auth login`.

## Evaluation
- Use the staff metric functions from `ir_project_skeleton/run_frontend_in_colab.ipynb` unchanged.
- Tune on the tuning split and report on the held-out split (see PLAN.md). Log quality and average time for every engine version; the report needs graphs of both.
