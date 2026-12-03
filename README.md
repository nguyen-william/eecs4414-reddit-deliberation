# Reddit Deliberation: Effects of the Top k% of Users on Dyadic Conversation

EECS 4414 Information Networks, Fall 2026 — course project code.
Team: Omid Firouzinia, Beyza Ataman, William Nguyen, Jason Hu (all authors contributed equally).

We model each subreddit as a two-layer network (reply trees + a who-replies-to-whom user network) following
Gao, Ye and Ackland, and ask:

- **RQ1** — do Gao et al.'s structural findings (subreddit ranking; small-world, heavy-tailed user networks) hold on
  2017 Reddit data?
- **RQ2** — which k% of users, if removed, destroy the most dyadic (back-and-forth) conversations, and how close do
  simple centrality rankings get to greedy + CELF?

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 -m tests.test_actor_layer        # 11 unit tests, should print "all 11 tests passed"
```

Tested with Python 3.13, NetworkX 3.6–3.7, pandas 3.0, powerlaw 2.0, Matplotlib 3.11. All sampling uses seed 0.

## Data

The data is **not** in this repository (the files are 80–250 MB each). It comes from the ConvoKit subreddit corpora
(Chang et al., 2020), filtered to threads whose post was made in 2017 and that have 5–1,400 comments; comments by
deleted accounts are dropped. Put the cleaned files in `data/` (git ignores it):

```
data/<sub>_2017_final.csv               comment_id, thread_id, parent_id, author, timestamp
data/<sub>_2017_post_authors_final.csv  thread_id, post_author
```

for `<sub>` in `toronto`, `canada`, `soccer`, `gaming`, `funny`.

| Subreddit | Threads | Comments | Users in the actor layer |
|---|---|---|---|
| r/toronto | 12,020 | 517,756 | 25,186 |
| r/canada | 28,228 | 1,778,350 | 90,781 |
| r/soccer | 81,144 | 5,609,305 | 149,491 |
| r/gaming | 112,913 | 4,231,931 | 691,544 |
| r/funny | 99,911 | 4,506,921 | 830,648 |

## How each result in the report is produced

| Report result | Command | Output | Owner |
|---|---|---|---|
| Data cleaning (ConvoKit → `data/*.csv`) | *to be added* | `data/` | Beyza |
| Table 1 — reply-tree depth and width | *to be added* (r/funny row: `python3 analysis/tree_stats.py data/funny_2017_final.csv`) | | Beyza |
| Subreddit ranking (Gao P10) | *to be added*, uses `src/metrics.py` | | William |
| Table 2 — actor-layer properties (RQ1) | `python3 -m scripts.run_network --data data` | `results/rq1_network.csv` | Omid |
| Figure 2 — degree distribution (RQ1) | same command | `results/fig2_degree_ccdf.pdf` | Omid |
| RQ2 baselines (degree, PageRank, betweenness) | same command | `results/baselines/<sub>_<method>.csv` | Omid |
| Dyad graph $D$ (RQ2) | `cd data && python3 ../src/rq2/dyadic.py --csv <sub>_2017_final.csv` | `data/<sub>_2017_dyadic_final.txt` | Jason |
| RQ2 removal runs (greedy + CELF and 5 baselines) | `python3 src/rq2/dyadic_algorithms.py --edgelists data/<sub>_2017_dyadic_final.txt --outdir results/rq2/<sub> --betweenness-sources 10` (r/gaming: add `--percentage 40`) | `results/rq2/<sub>/` | Jason |
| P10 before/after removal (RQ2) | `python3 src/rq2/dyadic_effects.py --csv data/<sub>_2017_final.csv --outdir results/deliberation/<sub>` | `results/deliberation/<sub>/` | Jason |
| Tables 4–7 and Figure 5 (RQ2) | `python3 analysis/make_report_tables.py` | `results/report/tables/`, `results/report/figures/` | Jason / Omid |
| Table 8 — greedy vs. actor-layer overlap | `python3 analysis/rq2_overlap.py` | `results/report/rq2_overlap_greedy_vs_actor_layer.csv` | Omid |
| Figure 2 — P10 scatter (r/toronto) | `python3 analysis/make_p10_scatter.py` | `results/report/figures/fig6_p10_scatter.pdf` | Omid |
| Betweenness weight check | `python3 analysis/compare_betweenness.py data/toronto_2017_dyadic_final.txt 10` | printed | Omid |

Quick check on one subreddit (prints basic counts in seconds):
`python3 -m scripts.run_actor_layer data/toronto_2017_final.csv r/toronto`

Runtime of `run_network` on a 2-core, 7 GB machine: about 6 min (r/toronto) to 58 min (r/funny) per subreddit.
Each subreddit is saved separately in `results/rq1_rows/` and `results/degree_ccdf/`, so subreddits can be run one at a
time (`python3 -m scripts.run_network toronto=data/toronto_2017_final.csv`); the table and figure are rebuilt from
everything saved.

## Code layout

| Path | What it does |
|---|---|
| `src/actor_layer.py` | Builds the actor layer: weighted directed user network, edge u → v = u replied to v (weight = count). Replies to the post go to the post author; bots, deleted users and self-replies are skipped |
| `src/network.py` | Clustering, path length, Erdős–Rényi and configuration-model baselines, small-world σ, power-law vs lognormal test, degree / PageRank / betweenness rankings; sampling for subreddits above 50,000 users |
| `src/metrics.py` | Gao et al. thread metrics (depth, width), Quadrant-I thresholds and P10 subreddit ranking |
| `scripts/run_network.py` | Runs the RQ1 actor-layer analysis and saves Table 2, Figure 2 and the RQ2 baselines |
| `scripts/run_actor_layer.py` | Quick check of one subreddit's actor layer |
| `tests/test_actor_layer.py` | Unit tests on a hand-built thread with a known answer, plus checks of the sampling and σ |
| `docs/network.md` | Details of the actor-layer method, sampling rules and every output column |
| `src/rq2/dyadic.py` | Builds the reply trees and the dyad graph $D$ (edge weight `num` = number of maximal dyadic conversations, `len` = their total length) |
| `src/rq2/dyadic_algorithms.py` | Greedy + CELF and the baselines on $D$ (dyadic score, degree, PageRank, sampled betweenness, random over 11 seeds); removal curves and runtimes |
| `src/rq2/dyadic_effects.py` | Removes greedy's top k% from the reply trees and recomputes dyad counts, average length and the deliberative share P10 |
| `analysis/` | Scripts that turn the RQ2 outputs into the report's tables and figures, plus the r/funny Table 1 stats and the betweenness check |
| `docs/rq2_fixes.diff` | What was changed in Jason's RQ2 code (see below) |

Changes to the RQ2 code after the runs in `results/rq2/` (shown in `docs/rq2_fixes.diff`):
betweenness now uses `1/num` as the distance (NetworkX reads the weight as a distance, so before, pairs with more
conversations counted as farther apart; on r/toronto and r/funny this changes the results by at most 3.3 points), the
`k*.pdf` titles now show the subreddit instead of "r/deliberation", and both files run on Python 3.13
(`from __future__ import annotations`). The CSVs in `results/rq2/` were made before the betweenness change.

Note: `src/metrics.py` expects ConvoKit column names. With the cleaned files, rename first:
`comment_id → utterance_id`, `parent_id → reply_to`, `thread_id → conversation_id`, and add a `subreddit` column.

## Building `code.zip` for submission

```bash
git archive -o code.zip HEAD
```

This packs exactly the committed files, so the data folder (ignored by git) is never included.
