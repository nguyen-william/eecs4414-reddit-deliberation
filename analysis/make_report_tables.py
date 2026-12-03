"""Build the RQ2 tables (rows only, for \\inputrows in Overleaf) and Figure 5 of the final report from the RQ2 outputs.

Inputs : results/rq2/<sub>/rq2_curves.csv, rq2_*_summary.json   (src/rq2/dyadic_algorithms.py)
         results/deliberation/<sub>/<sub>_deliberation_curve.csv  (src/rq2/dyadic_effects.py)
Outputs: results/report/tables/*.tex, results/report/rq2_destroyed_summary.csv, results/report/figures/fig5_gaming_extended.pdf
Run from the repo root:  python analysis/make_report_tables.py
"""
import glob, json, os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SUBS = ['toronto', 'canada', 'soccer', 'gaming', 'funny']
METHODS = ['celf', 'dyadic', 'degree', 'pagerank', 'betweenness', 'random']
T, F = 'results/report/tables', 'results/report/figures'
os.makedirs(T, exist_ok=True); os.makedirs(F, exist_ok=True)

def curves(sub, folder=None):                      # one CSV per subreddit: method x k_percent
    return pd.read_csv(f'results/rq2/{folder or sub}/rq2_curves.csv')

def total_W(c):                                    # all dyadic conversations = what is left at k = 0 for greedy
    return float(c[(c.method == 'celf') & (c.k_percent == 0)].remaining_num.iloc[0])

def at(c, m, k, col='remaining_num'):              # value of one method at one k
    return float(c[(c.method == m) & (c.k_percent == k)][col].iloc[0])

def thousands(x):                                  # 1234567 -> 1{,}234{,}567 for LaTeX
    return f'{x:,}'.replace(',', '{,}')

# --- Table 4: % of dyadic conversations destroyed at k = 1, 5, 10% (best in bold) ---
lines, summary = [], []
for i, sub in enumerate(SUBS):
    c = curves(sub); W = total_W(c)
    for k in (1, 5, 10):
        raw = {m: 100 * (1 - at(c, m, k) / W) for m in METHODS}
        d = {m: round(raw[m], 1) for m in METHODS}
        best = max((m for m in METHODS if m != 'random'), key=raw.get)        # bold the true best, not a rounding tie
        cells = [(r'\textbf{%.1f}' if m == best else '%.1f') % d[m] for m in METHODS]
        lines.append(f"{'r/' + sub if k == 1 else ''} & {k}\\% & " + ' & '.join(cells) + r' \\')
        summary.append({'subreddit': sub, 'k_percent': k, **{f'{m}_destroyed_pct': d[m] for m in METHODS}})
    if i < len(SUBS) - 1:
        lines.append(r'\midrule')
open(f'{T}/rq2_destroyed_rows.tex', 'w').write('\n'.join(lines) + '\n')
pd.DataFrame(summary).to_csv('results/report/rq2_destroyed_summary.csv', index=False)

# --- Table 5: dyad graph size (thousands) + running time summed over k = 1..10 ---
lines = []
for sub in SUBS:
    js = json.load(open(glob.glob(f'results/rq2/{sub}/rq2_*_summary.json')[0]))
    c = curves(sub); c = c[(c.k_percent >= 1) & (c.k_percent <= 10)]
    rt = c.groupby('method').runtime_s.sum()
    cells = [f"{js[x] / 1e3:,.1f}" for x in ('n', 'm', 'W_tot')] + [f'{rt[m]:.1f}' for m in METHODS]
    lines.append(f'r/{sub} & ' + ' & '.join(x.replace(',', '{,}') for x in cells) + r' \\')
open(f'{T}/rq2_graph_runtime_rows.tex', 'w').write('\n'.join(lines) + '\n')

# --- Table 6: P10 before/after greedy removal + average length 0 -> 10% (sorted by P10) ---
rows = []
for sub in SUBS:
    dl = pd.read_csv(f'results/deliberation/{sub}/{sub}_deliberation_curve.csv').set_index('k').deliberation * 100
    c = curves(sub)
    rows.append((dl[0], f"r/{sub} & {dl[0]:.2f} & {dl[1]:.2f} & {dl[10]:.2f} & {100 * (1 - dl[1] / dl[0]):.1f} & "
                        f"{100 * (1 - dl[10] / dl[0]):.1f} & {at(c, 'celf', 0, 'remaining_len'):.2f} $\\rightarrow$ "
                        f"{at(c, 'celf', 10, 'remaining_len'):.2f} \\\\"))
open(f'{T}/p10_rows.tex', 'w').write('\n'.join(r for _, r in sorted(rows, reverse=True)) + '\n')

# --- Table 7: average length of the conversations left at k = 10%, every method ---
lines = []
for sub in SUBS:
    c = curves(sub)
    cells = [f"{at(c, 'celf', 0, 'remaining_len'):.2f}"] + [f"{at(c, m, 10, 'remaining_len'):.2f}" for m in METHODS]
    lines.append(f'r/{sub} & ' + ' & '.join(cells) + r' \\')
open(f'{T}/avglen_rows.tex', 'w').write('\n'.join(lines) + '\n')

# --- Figure 5: r/gaming with k up to 40% (same look as Figure 4) ---
STYLE = {'celf': dict(color='#C8102E', lw=2.0, ls='-', label='Greedy+CELF'),
         'dyadic': dict(color='tab:blue', lw=1.2, ls='--', label='Dyadic score'),
         'degree': dict(color='tab:green', lw=1.2, ls=':', label='Degree'),
         'pagerank': dict(color='tab:purple', lw=1.2, ls='-.', label='PageRank'),
         'betweenness': dict(color='tab:orange', lw=1.2, ls=(0, (5, 1)), label='Betweenness'),
         'random': dict(color='gray', lw=1.2, ls=':', label='Random')}
c = curves('gaming'); W = total_W(c)
fig, ax = plt.subplots(figsize=(3.4, 2.6))
for m in METHODS:
    g = c[c.method == m].sort_values('k_percent')
    ax.plot(g.k_percent, 100 * g.remaining_num / W, **STYLE[m])
ax.set_xlabel('users removed (%)', fontsize=8); ax.set_ylabel('dyadic conv. left (%)', fontsize=8)
ax.set_title('r/gaming, $k$ = 0–40%', fontsize=9); ax.tick_params(labelsize=7)
ax.set_xlim(0, 40); ax.set_ylim(0, 102); ax.grid(alpha=.3, lw=.5)
ax.legend(fontsize=6.5, ncol=3, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.28))
fig.tight_layout(); fig.savefig(f'{F}/fig5_gaming_extended.pdf'); plt.close(fig)
print('wrote', T, 'and', F)
