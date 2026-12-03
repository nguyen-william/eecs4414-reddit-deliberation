"""
Next find the effects that the k% have on deliberation
That means that for some k percent, we need to build the original network again without the set of top k users
    - Letting X be the prefix sum of the top k percent and x being k percent, 
    - We must compute x, rebuild graphs and analyze, then accumulate and compute x + 1
    - For dyadic analysis, keep structure but remove nodes by nulling user field
    - For maximum and average analysis, 

Then calculate dyadic number and average length
Finally, perform the same computations but for the maximum and average metrics
"""
from __future__ import annotations  # lets the file run on Python 3.13 and older too

import argparse
import os
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence, Set, Tuple
from dyadic import load_comments, build_discussion_layer_with_actor, build_dyadic_network
from dyadic_algorithms import marginal_gain


import networkx as nx
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

DYADIC_X = 8.1
DYADIC_Y = 3.8

# ---------------------------------------------------------------------------
# Selection algorithms
# ---------------------------------------------------------------------------


def find_measures(graphs: Dict[str, nx.DiGraph], S: Iterable[str]) -> Tuple[Plot, int]:
    """
    Parameters:
        G: Forest of directed trees to find dyadic measures
    
    Returns:
        tot_num: Total number of dyadic conversations in post represented by <G>
        tot_len: Average length of dyadic conversations in post represented by <G>
    """

    def _dfs(node: str, parent: str = "", grandparent: str = "", curr_len: int = 0):
        """
        Parameters: 
            G: A directed tree
            node: Currently accessed node
            parent: The parent of <node>
            grandparent: Ancestor node two levels above <node>
            curr_len: Current length of alternating sequence

        Returns:
            tot_num = Total number of maximal dyadic sequences along the simple path from head to <node>
            avg_len = Average length of dyadic sequences along the simple path from head to <node>
        """
        tot_len = tot_num = 0
        children = set(G.neighbors(node))

        # Alternating sequences MUST have at least 3 nodes
        if grandparent and grandparent in node_data:
            # node is in top k%, break chain
            if node_data[node] in S:
                if curr_len >= 3:
                    tot_len += curr_len
                    tot_num += 1
                curr_len = 0
            # Non-leaf node case, maximal chain reached when chain breaks at <node>
            elif node_data[grandparent] != node_data[node] and curr_len >= 3:
                tot_len += curr_len
                tot_num += 1
                curr_len = 2    
            # Leaf node case, 
            elif not children and node_data[grandparent] == node_data[node]:
                tot_len += curr_len
                tot_num += 1

        for child in children:
            found_num, found_len = _dfs(child, node, parent, curr_len + 1)
            tot_len += found_len
            tot_num += found_num

        return tot_num, tot_len

    S = set(S)
    plot: Plot = Plot()
    deliberative_num: int = 0
    
    for G in graphs.values():
        node_data = nx.get_node_attributes(G, "actor")
        roots = {rootnode for rootnode, indegree in G.in_degree if indegree == 0}
        for root in roots:
            found_num, found_len = _dfs(root)
            plot.count.append(found_num)
            if found_num:
                plot.avg_len.append(found_len / found_num)
                if found_num >= DYADIC_X and found_len / found_num >= DYADIC_Y:
                    deliberative_num += 1
            else:
                plot.avg_len.append(0)

    return plot, deliberative_num

# ---------------------------------------------------------------------------
# Experiment driver
# ---------------------------------------------------------------------------


@dataclass
class Curve:
    k: List[int] = field(default_factory=list)
    deliberation: List[float] = field(default_factory=list)


@dataclass
class Plot:
    count: List[float] = field(default_factory=list)
    avg_len: List[float] = field(default_factory=list)


def run_experiment(
    discussion_graph: Dict[str, nx.DiGraph],
    dyadic_graph: nx.Graph,
    percent_grid: Sequence[float] = tuple(range(1, 11)),
    outdir: str = "deliberation_results",
    verbose: bool = True,
    subreddit: str = "",
) -> Curve:
    """Compute top k%, plot effects of k on dyadic measures, return deliberation curve"""
    import heapq

    start = time.time()
    S: Set[str] = set()
    counter = 0
    heap: List[Tuple[int, int, str, int]] = []
    plot: Plot = Plot()
    curve: Curve = Curve()
    posts = len(discussion_graph)
    milestones = [0] + [max(1, int(round(p / 100.0 * dyadic_graph.number_of_nodes()))) for p in percent_grid]

    for x in dyadic_graph.nodes():
        g = marginal_gain(dyadic_graph, x, S)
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
                t += 1
                continue
            # stale: recompute exactly and push back
            g = marginal_gain(dyadic_graph, x, S)
            if g:
                heapq.heappush(heap, (-g, counter, x, t))
            counter += 1

        plot, deb_num = find_measures(discussion_graph, S)
        print(deb_num)
        plot_dyadic_measures(plot, subreddit, os.path.join(outdir, f"k{percent}.pdf"))   # was the outdir name -> "r/deliberation"
        curve.k.append(percent)
        curve.deliberation.append(deb_num / posts)

        if verbose:
            print(f"  k{percent} in {time.time()-start:.2f}s")

    return curve


def curve_to_dataframe(curve: Curve, subreddit: str) -> pd.DataFrame:
    rows = []
    for i, k in enumerate(curve.k):
        rows.append({
            "subreddit": subreddit,
            "k": k,
            "deliberation": curve.deliberation[i]
        })
    return pd.DataFrame(rows)

def ranking_to_dataframe(plot: Plot) -> pd.DataFrame:
    rows = []
    for i, count in enumerate(plot.count):
        rows.append({
            "count": count,
            "avg_len": plot.avg_len[i]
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


def plot_deliberation(curve: Curve,
                 sub: str,
                 out_pdf: str,
                 percentage: int = 11) -> None:
    """
    x-axis: percentage of nodes removed.
    y-axis: dyadic deliberation metric, where X=10 ie top 10% of posts.
    """
    matplotlib.use("Agg")       # Simple environment, just generate image

    fig, ax = plt.subplots(1, 1, figsize=(5.2, 4.2))
    ylabel = ("Dyadic Metric P_10")

    y = curve.deliberation
    ax.plot(curve.k, y, linewidth=1.8, markersize=4,
            markeredgewidth=0.6)

    ax.set_title(f"r/{sub}", fontsize=10)
    ax.set_xlabel("Percentage of author nodes removed (%)", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(list(range(0, percentage)))

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_pdf}")


def plot_dyadic_measures(plot: Plot, sub: str, out_pdf: str):
    """
    x-axis: dyadic conversation count
    y-axis: average dyadic conversation length
    """
    matplotlib.use("Agg")       # Simple environment, just generate image

    fig, ax = plt.subplots(1, 1, figsize=(5.2, 4.2))
    ylabel = ("average dyadic conversation length")

    y = plot.avg_len
    ax.plot(plot.count, y, marker="o", linestyle="none", markersize=4,
            markeredgewidth=0.6)

    ax.set_title(f"r/{sub}", fontsize=10)
    ax.set_xlabel("dyadic conversation count", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(True, alpha=0.3)
    # ax.set_xticks(list(range(0, 121, 40)))
    # ax.set_yticks(list(range(0, 11, 2)))

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_pdf}")


def main() -> None:
    ap = argparse.ArgumentParser(description="RQ2: Measure effects of top k%% on deliberation.")
    ap.add_argument("--csv", required=True, help="csv file, named <subreddit>_2017_dyadic_final.txt.")
    ap.add_argument("--outdir", default="deliberation_results", help="Directory for CSV outputs and figures.")
    ap.add_argument("--percentage", type=int, default=10)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    curve: Curve = None
    all_rows: List[pd.DataFrame] = []

    sub = os.path.basename(args.csv).split("_")[0]
    print(f"\n=== {sub} ({args.csv}) ===")
    G1 = build_discussion_layer_with_actor(load_comments(args.csv))
    G2 = build_dyadic_network(G1)
    if G2.number_of_nodes() == 0:
        print("  empty graph, skipping")
    else:
        curve = run_experiment(G1, G2, tuple(range(1, args.percentage+1)), args.outdir, subreddit=sub)
        all_rows.append(curve_to_dataframe(curve, sub))

    if not all_rows:
        print("Nothing to plot.")
        return

    df = pd.concat(all_rows, ignore_index=True)
    df.to_csv(os.path.join(args.outdir, f"{sub}_deliberation_curve.csv"), index=False)
    print(f"\nWrote {os.path.join(args.outdir, f'{sub}_deliberation_curve.csv')} ({len(df)} rows)")

    plot_deliberation(curve, sub, os.path.join(args.outdir, f"deliberation_{sub}.pdf"), args.percentage+1)


if __name__ == "__main__":
    main()