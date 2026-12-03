"""
src/algorithms.py  —  P3 deliverables for the D2 milestone.

Implements, for a dyad graph D:
  * f(S): total weight of dyad edges incident to S          (num attribute)
  * ell(S): total length of those edges                     (len attribute)
  * greedy and CELF for max f(S) with |S| <= k
  * baselines: dyadic score, degree, PageRank, betweenness, random
  * the experiment driver that removes k = 1..10% of nodes and records
    (total dyadic conversations remaining, average conversation length remaining)
  * Figure 3: one panel per subreddit, x = % nodes removed,
    y = total dyadic conversations (and a second y for average length).

Edge attributes: "num" = number of dyadic conversations on the edge,
                 "len" = total length (comments) of those conversations.
"""
from __future__ import annotations  # lets the file run on Python 3.13 and older too

import argparse
import json
import os
import random
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

# TODO modify greedy_celf (and other algos) to return curves 0-k instead of one k at a time
# TODO might need to modify remaining_stats such that it becomes a residual function instead.
# TODO might want to make total weight and total length global variables
# TODO fix y-axis of plot, want standardized ticks
# TODO decide if want y log scaled

# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_dyad_graph(path: str) -> nx.Graph:
    """Load a dyad graph from an edgelist written by nx.write_edgelist(..., data=True).

    The edgelist lines look like:  u v {'num': 3, 'len': 11}
    """
    return nx.read_edgelist(path)

# ---------------------------------------------------------------------------
# Objective and derived quantities
# ---------------------------------------------------------------------------

def total_weight(G: nx.Graph) -> int:
    """W_tot: total number of dyadic conversations in D."""
    return sum(int(d["num"]) for _, _, d in G.edges(data=True))


def total_length(G: nx.Graph) -> int:
    """ell_tot: total length (in comments) of all dyadic conversations in D."""
    return sum(int(d["len"]) for _, _, d in G.edges(data=True))


def f_of_set(G: nx.Graph, S: Iterable[str]) -> int:
    """f(S) = total 'num' weight of edges incident to at least one node in S."""
    S = set(S)
    return sum(int(d["num"]) for u, v, d in G.edges(data=True) if u in S or v in S)


def ell_of_set(G: nx.Graph, S: Iterable[str]) -> int:
    """Total 'len' weight of edges incident to S (numerator of average length after removal)."""
    S = set(S)
    return sum(int(d["len"]) for u, v, d in G.edges(data=True) if u in S or v in S)


def remaining_stats(G: nx.Graph, S: Iterable[str]) -> Tuple[int, float]:
    """After removing S, return (remaining total conversations, remaining average length).

    Remaining conversations = W_tot - f(S).
    Remaining average length = (ell_tot - ell(S)) / (W_tot - f(S)), or 0 if no edges remain.
    """
    S = set(S)
    removed_num = f_of_set(G, S)
    removed_len = ell_of_set(G, S)
    rem_num = total_weight(G) - removed_num
    rem_len = total_length(G) - removed_len
    if rem_num <= 0:
        return 0, 0.0
    return rem_num, rem_len / rem_num


def marginal_gain(G: nx.Graph, x: str, S: Set[str]) -> int:
    """Delta(x | S) = sum of w(x, v) over neighbours v of x not already in S."""
    return sum(int(G[x][v]["num"]) for v in G.neighbors(x) if v not in S)


# ---------------------------------------------------------------------------
# Selection algorithms
# ---------------------------------------------------------------------------

def greedy(G: nx.Graph, k: int, verbose: bool = False) -> Tuple[List[str], float]:
    """Plain greedy: k rounds, each scanning all remaining candidates."""
    start = time.time()
    S: Set[str] = set()
    order: List[str] = []
    candidates = list(G.nodes())
    for _ in range(min(k, len(candidates))):
        best_node, best_gain = None, -1
        for x in candidates:
            if x in S:
                continue
            g = marginal_gain(G, x, S)
            if g > best_gain:
                best_node, best_gain = x, g
        if best_node is None:
            break
        S.add(best_node)
        order.append(best_node)
    if verbose:
        print(f"  greedy: |S|={len(S)} f(S)={f_of_set(G, S)} in {time.time()-start:.2f}s")
    return order, time.time() - start


def greedy_celf(G: nx.Graph, k: int, curves: Dict[str, Curve], verbose: bool = False) -> Ranking:
    """
    Greedy with CELF lazy evaluation. Uses a binary heap of (-gain, counter, node, timestamp).
    Use k as percentage weight and modify curves as subroutine.
    """
    import heapq

    start = time.time()
    S: Set[str] = set()
    order: List[str] = []
    counter = rank = 0
    heap: List[Tuple[int, int, str, int]] = []
    ranking: Ranking = Ranking()
    n = G.number_of_nodes()
    tot_weight = total_weight(G)
    milestones = [0] + [max(1, int(round(p / 100.0 * n))) for p in range(1, k+1)]
    for x in G.nodes():
        g = marginal_gain(G, x, S)
        heapq.heappush(heap, (-g, counter, x, 0))
        counter += 1

    t = 0
    for percent, milestone in enumerate(milestones):
        start = time.time()
        while len(S) < milestone and heap:
            neg_gain, _, x, ts = heapq.heappop(heap)
            if ts == t:
                # fresh upper bound: select
                S.add(x)
                order.append(x)
                t += 1

                rank += 1
                ranking.rank.append(rank)
                ranking.user.append(x)
                ranking.gain.append(-neg_gain)
                continue
            # stale: recompute exactly and push back
            g = marginal_gain(G, x, S)
            if g:
                heapq.heappush(heap, (-g, counter, x, t))
            counter += 1

        rem_num_c, rem_len_c = remaining_stats(G, order)
        curves["celf"].k_percent.append(percent)
        curves["celf"].remaining_num.append(rem_num_c)
        curves["celf"].remaining_len.append(rem_len_c)
        curves["celf"].runtime_s.append(time.time() - start)

        if verbose:
            print(f"  celf:   |S|={len(S)} f(S)={tot_weight-rem_num_c} in {time.time()-start:.2f}s")

        if not rem_num_c:
            return

    return ranking

def rank_by_score(G: nx.Graph, score: Dict[str, float], k: int) -> List[str]:
    """Take the top-k nodes by precomputed scores, breaking ties by node name."""
    return sorted(score, key=lambda x: (-score[x], x))[:k]


def dyadic_score(G: nx.Graph) -> Dict[str, float]:
    """s(u) = sum over neighbours v of w(u, v)  (weighted degree in D)."""
    return {u: sum(int(G[u][v]["num"]) for v in G.neighbors(u)) for u in G.nodes()}


def degree_score(G: nx.Graph) -> Dict[str, float]:
    """Unweighted degree in D."""
    return {u: G.degree(u) for u in G.nodes()}


def pagerank_score(G: nx.Graph) -> Dict[str, float]:
    """PageRank on D using 'num' as edge weight."""
    return nx.pagerank(G, weight="num")

def betweenness_score(G: nx.Graph, sample_sources: int = 10, seed: int = 4414) -> Dict[str, float]:
    """Betweenness centrality with sampled source nodes (k=sample_sources), on the largest component."""
    if G.number_of_nodes() == 0:
        return {}
    # Largest connected component; map back to original node names.
    lcc = max(nx.connected_components(G), key=len)
    H = G.subgraph(lcc).copy()
    # NetworkX reads the weight as a DISTANCE. "num" is a strength (more conversations = closer),
    # so turn it into a distance first: two users with many conversations are 1/num apart.
    for _, _, d in H.edges(data=True):
        d["dist"] = 1.0 / int(d["num"])
    if H.number_of_nodes() <= sample_sources:
        return nx.betweenness_centrality(H, weight="dist", seed=seed)
    return nx.betweenness_centrality(H, k=sample_sources, weight="dist", seed=seed)


def random_sets(G: nx.Graph, k: int, seeds: Sequence[int]) -> List[List[str]]:
    """One random k-set per seed."""
    nodes = list(G.nodes())
    out = []
    for s in seeds:
        rng = random.Random(s)
        out.append(rng.sample(nodes, min(k, len(nodes))))
    return out


# ---------------------------------------------------------------------------
# Experiment driver
# ---------------------------------------------------------------------------

# Use dataclass with fields to instantiate attributes with a default mutable value
@dataclass
class Curve:
    method: str
    k_percent: List[float] = field(default_factory=list)
    remaining_num: List[float] = field(default_factory=list)   # mean over seeds for random
    remaining_len: List[float] = field(default_factory=list)
    runtime_s: List[float] = field(default_factory=list)
    remaining_num_sd: List[float] = field(default_factory=list)
    remaining_len_sd: List[float] = field(default_factory=list)


@dataclass
class Ranking:
    rank: List[int] = field(default_factory=list)
    user: List[str] = field(default_factory=list)
    gain: List[int] = field(default_factory=list)


def run_experiment(
    G: nx.Graph,
    percent_grid: Sequence[float] = tuple(range(11)),
    random_seeds: Sequence[int] = tuple(range(11)),
    betweenness_sources: int = 10,
    verbose: bool = True,
) -> Dict[str, Curve]:
    """Run all six methods for every k = p% of |U| and return one Curve per method."""
    n = G.number_of_nodes()
    W_tot, ell_tot = total_weight(G), total_length(G)
    if verbose:
        print(f"Graph: n={n}, m={G.number_of_edges()}, W_tot={W_tot}, ell_tot={ell_tot}")

    # Precompute the expensive scores once.
    if verbose:
        print("Precomputing scores (dyadic, degree, pagerank, betweenness)...")
    scores = {
        "dyadic": dyadic_score(G),
        "degree": degree_score(G),
        "pagerank": pagerank_score(G),
        "betweenness": betweenness_score(G, sample_sources=betweenness_sources),
    }

    curves: Dict[str, Curve] = {m: Curve(m) for m in
                                ["celf", "dyadic", "degree", "pagerank", "betweenness", "random"]}

    ranking: Ranking = greedy_celf(G, max(percent_grid), curves, verbose=verbose)

    for p in percent_grid:
        k = max(1, int(round(p / 100.0 * n)))
        if verbose:
            print(f"--- k = {k} ({p}% of {n}) ---")

        start = time.time()
        for method, score in scores.items():
            t0 = time.time()
            chosen = rank_by_score(G, score, k)
            rem_num, rem_len = remaining_stats(G, chosen)
            curves[method].k_percent.append(p)
            curves[method].remaining_num.append(rem_num)
            curves[method].remaining_len.append(rem_len)
            curves[method].runtime_s.append(time.time() - t0)

        # Random: average over seeds, report mean and sd.
        rem_nums, rem_lens = [], []
        t0 = time.time()
        for chosen in random_sets(G, k, random_seeds):
            rn, rl = remaining_stats(G, chosen)
            rem_nums.append(rn)
            rem_lens.append(rl)
        curves["random"].k_percent.append(p)
        curves["random"].remaining_num.append(float(np.mean(rem_nums)))
        curves["random"].remaining_len.append(float(np.mean(rem_lens)))
        curves["random"].remaining_num_sd.append(float(np.std(rem_nums, ddof=0)))
        curves["random"].remaining_len_sd.append(float(np.std(rem_lens, ddof=0)))
        curves["random"].runtime_s.append((time.time() - t0) / len(random_seeds))

        if verbose:
            print(f"  Done in {time.time()-start:.2f}s")

    return curves, ranking


def curves_to_dataframe(curves: Dict[str, Curve], subreddit: str) -> pd.DataFrame:
    rows = []
    for method, c in curves.items():
        for i, p in enumerate(c.k_percent):
            rows.append({
                "subreddit": subreddit,
                "method": method,
                "k_percent": p,
                "remaining_num": c.remaining_num[i],
                "remaining_len": c.remaining_len[i],
                "remaining_num_sd": c.remaining_num_sd[i] if i < len(c.remaining_num_sd) else 0.0,
                "remaining_len_sd": c.remaining_len_sd[i] if i < len(c.remaining_len_sd) else 0.0,
                "runtime_s": c.runtime_s[i],
            })
    return pd.DataFrame(rows)

def ranking_to_dataframe(ranking: Ranking) -> pd.DataFrame:
    rows = []
    for i, rank in enumerate(ranking.rank):
        rows.append({
            "rank": rank,
            "user": ranking.user[i],
            "gain": ranking.gain[i]
        })
    return pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

METHOD_STYLE = {
    "greedy":      dict(color="#d62728", marker="o", linestyle="-",  label="Greedy"),
    "celf":        dict(color="#ff7f0e", marker="s", linestyle="--", label="Greedy+CELF"),
    "dyadic":      dict(color="#1f77b4", marker="^", linestyle="-.", label="Dyadic score"),
    "degree":      dict(color="#2ca02c", marker="v", linestyle=":",  label="Degree"),
    "pagerank":    dict(color="#9467bd", marker="D", linestyle="-",  label="PageRank"),
    "betweenness": dict(color="#8c564b", marker="P", linestyle="--", label="Betweenness"),
    "random":      dict(color="#7f7f7f", marker="x", linestyle=":",  label="Random (mean, 10 seeds)"),
}


def plot_figure3(curves_by_sub: Dict[str, Dict[str, Curve]],
                 out_pdf: str,
                 metric: str = "remaining_num",
                 percentage: int = 11) -> None:
    """Figure 3: one panel per subreddit.

    x-axis: percentage of nodes removed.
    y-axis: total number of dyadic conversations remaining (metric='remaining_num')
            or average conversation length remaining (metric='remaining_len').
    """
    matplotlib.use("Agg")       # Simple environment, just generate image

    subs = list(curves_by_sub.keys())
    n_panels = len(subs)
    fig, axes = plt.subplots(1, n_panels, figsize=(5.2 * n_panels, 4.2), squeeze=False)
    axes = axes[0]
    ylabel = ("Total dyadic conversations remaining"
              if metric == "remaining_num"
              else "Average dyadic conversation length remaining")

    for ax, sub in zip(axes, subs):
        curves = curves_by_sub[sub]
        for method, c in curves.items():
            style = METHOD_STYLE[method]
            y = c.remaining_num if metric == "remaining_num" else c.remaining_len
            ax.plot(c.k_percent, y, linewidth=1.8, markersize=4,
                    markeredgewidth=0.6, **style)
            if method == "random":
                sd = c.remaining_num_sd if metric == "remaining_num" else c.remaining_len_sd
                y_arr = np.asarray(y)
                sd_arr = np.asarray(sd)
                ax.fill_between(c.k_percent, y_arr - sd_arr, y_arr + sd_arr,
                                color=style["color"], alpha=0.15, linewidth=0)
        ax.set_title(f"r/{sub}", fontsize=10)
        ax.set_xlabel("Percentage of author nodes removed (%)", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(list(range(0, percentage)))
        # if metric == "remaining_num":
        #     ax.set_yscale("log")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_pdf}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="RQ2: remove users from the dyad graph and measure remaining deliberation.")
    ap.add_argument("--edgelists", nargs="+", required=True,
                    help="One or more dyad-graph edgelist files, named <subreddit>_2017_dyadic_final.txt.")
    ap.add_argument("--outdir", default="results", help="Directory for CSV outputs and Figure 3.")
    ap.add_argument("--betweenness-sources", type=int, default=100)
    ap.add_argument("--percentage", type=int, default=10)
    ap.add_argument("--metric", choices=["remaining_num", "remaining_len"], default="remaining_num",
                    help="Which quantity goes on the y-axis of Figure 3.")
    ap.add_argument("--all-metrics", action="store_true",
                    help="Also produce a second Figure 3 with average conversation length.")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    curves_by_sub: Dict[str, Dict[str, Curve]] = {}
    all_rows: List[pd.DataFrame] = []
    all_ranking: List[Ranking] = []

    for path in args.edgelists:
        sub = os.path.basename(path).split("_")[0]
        print(f"\n=== {sub} ({path}) ===")
        G = load_dyad_graph(path)
        if G.number_of_nodes() == 0:
            print("  empty graph, skipping")
            continue
        curves, ranking = run_experiment(G, tuple(range(args.percentage+1)), tuple(range(args.percentage+1)), args.betweenness_sources)
        curves_by_sub[sub] = curves
        all_rows.append(curves_to_dataframe(curves, sub))
        all_ranking.append(ranking_to_dataframe(ranking))

        # Per-subreddit JSON of runtimes and final numbers (handy for the report text).
        summary = {
            "subreddit": sub,
            "n": G.number_of_nodes(),
            "m": G.number_of_edges(),
            "W_tot": total_weight(G),
            "ell_tot": total_length(G),
            "runtime_s": {method: c.runtime_s for method, c in curves.items()},
            "f_at_k10": {method: f_of_set(G, rank_by_score(G, dyadic_score(G), max(1, int(round(0.1 * G.number_of_nodes())))))
                         for method in ["greedy"]},  # placeholder; see CSV for all methods
        }
        with open(os.path.join(args.outdir, f"rq2_{sub}_summary.json"), "w") as fh:
            json.dump(summary, fh, indent=2)

    if not all_rows:
        print("Nothing to plot.")
        return

    df = pd.concat(all_rows, ignore_index=True)
    df.to_csv(os.path.join(args.outdir, "rq2_curves.csv"), index=False)
    print(f"\nWrote {os.path.join(args.outdir, 'rq2_curves.csv')} ({len(df)} rows)")

    df = pd.concat(all_ranking, ignore_index=True)
    df.to_csv(os.path.join(args.outdir, "rq2_greedy_ranking.csv"), index=False)
    print(f"\nWrote {os.path.join(args.outdir, 'rq2_greedy_ranking.csv')} ({len(df)} rows)")

    plot_figure3(curves_by_sub, os.path.join(args.outdir, "fig3_remaining_num.pdf"),
                 metric="remaining_num")
    if args.all_metrics:
        plot_figure3(curves_by_sub, os.path.join(args.outdir, "fig3_remaining_len.pdf"),
                     metric="remaining_len", percentage=args.percentage+1)


if __name__ == "__main__":
    main()