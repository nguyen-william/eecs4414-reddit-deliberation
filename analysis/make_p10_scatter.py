"""Figure 2 of the final report: r/toronto threads by number of dyadic conversations vs. their average length,
before and after removing greedy's top 10% of users. Dashed lines = the P10 thresholds.

Needs data/toronto_2017_final.csv (cleaned comments, on Google Drive; data/ is not in git).
Run from the repo root:  python analysis/make_p10_scatter.py
"""
import os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, 'src/rq2')                                   # Jason's RQ2 code
from dyadic import load_comments, build_discussion_layer_with_actor
import dyadic_effects as de

G1 = build_discussion_layer_with_actor(load_comments('data/toronto_2017_final.csv'))   # one reply tree per thread
rank = pd.read_csv('results/rq2/toronto/rq2_greedy_ranking.csv')                      # greedy's order of users
n = 16097                                                        # users in the r/toronto dyad graph D
S10 = set(rank.user.head(int(round(0.10 * n))))                  # greedy's top 10%
fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.9), sharey=True)
for ax, (title, S) in zip(axes, (('before removal', set()), ('top 10% removed', S10))):
    plot, deb = de.find_measures(G1, S)                          # per thread: #dyads and their average length
    x = np.array(plot.count, float); y = np.array(plot.avg_len, float)
    keep = x > 0                                                 # threads with at least one dyadic conversation
    ax.fill_between([de.DYADIC_X, 600], de.DYADIC_Y, 8, color='#C8102E', alpha=0.08, lw=0)   # deliberative area
    ax.scatter(x[keep], np.minimum(y[keep], 7.9), s=2, alpha=0.25, color='tab:blue', lw=0, rasterized=True)
    ax.axvline(de.DYADIC_X, color='#C8102E', lw=0.8, ls='--'); ax.axhline(de.DYADIC_Y, color='#C8102E', lw=0.8, ls='--')
    ax.set_xscale('log'); ax.set_xlim(0.8, 600); ax.set_ylim(2.8, 8)
    ax.set_title(title, fontsize=7); ax.tick_params(labelsize=6); ax.grid(alpha=0.25, lw=0.4)
    ax.set_xlabel('dyadic conversations', fontsize=6.5)
    print(f'{title}: P10 = {100 * deb / len(G1):.2f}%')
axes[0].set_ylabel('avg. length (comments)', fontsize=6.5)
fig.tight_layout(pad=0.3)
os.makedirs('results/report/figures', exist_ok=True)
fig.savefig('results/report/figures/fig6_p10_scatter.pdf', dpi=300)
