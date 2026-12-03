"""Check the betweenness weight issue: NetworkX reads the edge weight as a DISTANCE, but "num" is a strength.

Compares three versions (old: weight=num, unweighted, fixed: distance = 1/num) by the share of dyadic conversations
destroyed at k = 1, 5, 10%. Needs a dyad-graph edgelist made by src/rq2/dyadic.py, e.g.
    cd data && python ../src/rq2/dyadic.py --csv toronto_2017_final.csv        # -> toronto_2017_dyadic_final.txt
    python analysis/compare_betweenness.py data/toronto_2017_dyadic_final.txt 10
"""
import sys, time
import networkx as nx
sys.path.insert(0, 'src/rq2')
from dyadic_algorithms import load_dyad_graph, total_weight, f_of_set, rank_by_score, dyadic_score, degree_score

path, sources = sys.argv[1], int(sys.argv[2])
G = load_dyad_graph(path)
for u, v, d in G.edges(data=True):
    d['num'] = int(d['num']); d['dist'] = 1.0 / d['num']          # many conversations = close together
n, W = G.number_of_nodes(), total_weight(G)
H = G.subgraph(max(nx.connected_components(G), key=len)).copy()   # largest component, as in dyadic_algorithms

def destroyed(score):                                             # % destroyed at k = 1, 5, 10%
    return [round(100 * f_of_set(G, rank_by_score(G, score, max(1, int(round(p / 100 * n))))) / W, 1) for p in (1, 5, 10)]

for name, wt in (('old (weight=num as distance)', 'num'), ('unweighted', None), ('fixed (distance = 1/num)', 'dist')):
    t = time.time()
    bc = nx.betweenness_centrality(H, k=min(sources, H.number_of_nodes()), weight=wt, seed=4414)
    print(f'{name:30s} sources={sources}  destroyed @1/5/10% = {destroyed(bc)}  ({time.time() - t:.0f}s)')
print(f"{'dyadic score':30s} {destroyed(dyadic_score(G))}")
print(f"{'degree':30s} {destroyed(degree_score(G))}")
