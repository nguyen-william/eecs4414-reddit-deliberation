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
| Table 1 — reply-tree depth and width | *to be added* | | Beyza |
| Subreddit ranking (Gao P10) | *to be added*, uses `src/metrics.py` | | William |
| Table 2 — actor-layer properties (RQ1) | `python3 -m scripts.run_network --data data` | `results/rq1_network.csv` | Omid |
| Figure 2 — degree distribution (RQ1) | same command | `results/fig2_degree_ccdf.pdf` | Omid |
| RQ2 baselines (degree, PageRank, betweenness) | same command | `results/baselines/<sub>_<method>.csv` | Omid |
| Figure 3 — removal curves (RQ2) | *to be added* | `results/fig3_*.pdf` | Jason |
| Table 4 — % destroyed at k = 1, 5, 10% (RQ2) | *to be added* | | Jason |
| Runtime table (RQ2) | *to be added* | | Jason |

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

Note: `src/metrics.py` expects ConvoKit column names. With the cleaned files, rename first:
`comment_id → utterance_id`, `parent_id → reply_to`, `thread_id → conversation_id`, and add a `subreddit` column.

## Building `code.zip` for submission

```bash
git archive -o code.zip HEAD
```

This packs exactly the committed files, so the data folder (ignored by git) is never included.
