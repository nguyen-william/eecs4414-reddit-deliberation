"""Overlap between greedy's critical users (dyad graph D) and the most popular users of the actor layer G_A.

For each subreddit and k% (k = round(k% of the users in D), the same k greedy uses), report the share of greedy's
k users that are also in the top k of G_A by degree, PageRank and betweenness. Writes Table 8 of the final report.

Run from the repo root:  python analysis/rq2_overlap.py
"""
import json, glob, os
import pandas as pd

SUBS = ['toronto', 'canada', 'soccer', 'gaming', 'funny']
RQ2 = 'results/rq2'                 # greedy rankings + summaries (Jason)
BASE = 'results/baselines'          # top-10% actor-layer rankings (Omid)

rows = []
for sub in SUBS:
    n = json.load(open(glob.glob(f'{RQ2}/{sub}/rq2_*_summary.json')[0]))['n']          # users in D
    greedy = pd.read_csv(f'{RQ2}/{sub}/rq2_greedy_ranking.csv').user.astype(str).tolist()
    pop = {m: pd.read_csv(f'{BASE}/{sub}_{m}.csv').user.astype(str).tolist() for m in ('degree', 'pagerank', 'betweenness')}
    for p in (1, 5, 10):
        k = max(1, int(round(p / 100 * n)))                                               # same k as the RQ2 runs
        g = set(greedy[:k])
        row = dict(subreddit=sub, k_percent=p, k_users=k)
        for m, lst in pop.items():
            row[f'overlap_{m}_pct'] = round(100 * len(g & set(lst[:k])) / k, 1)
        rows.append(row)

df = pd.DataFrame(rows)
os.makedirs('results/report', exist_ok=True)
df.to_csv('results/report/rq2_overlap_greedy_vs_actor_layer.csv', index=False)
print(df.to_string(index=False))

# Table 8 rows for Overleaf (\inputrows{tables/overlap_rows.tex})
os.makedirs('results/report/tables', exist_ok=True)
with open('results/report/tables/overlap_rows.tex', 'w') as fh:
    for sub in SUBS:
        cells = []
        for p in (1, 5, 10):
            r = df[(df.subreddit == sub) & (df.k_percent == p)].iloc[0]
            cells += [f"{r[f'overlap_{m}_pct']:.0f}" for m in ('degree', 'pagerank', 'betweenness')]
        fh.write(f'r/{sub} & ' + ' & '.join(cells) + ' \\\\\n')
