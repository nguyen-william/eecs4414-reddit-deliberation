"""Table 1 reply-tree stats (threads, comments, placeholders, avg depth, avg width) from a cleaned CSV.

Used for the r/funny row. The raw corpus is not needed: each missing parent becomes ONE placeholder under the post,
so depth can be slightly low and width slightly high vs. the original script (r/toronto: 6.26/13.13 vs 6.55/12.21).
Run:  python analysis/tree_stats.py data/funny_2017_final.csv
"""
import sys, pandas as pd
from collections import defaultdict, deque

def stats(path):
    df = pd.read_csv(path, dtype=str, usecols=['comment_id','thread_id','parent_id','author'])
    out = dict(rows=len(df), threads_all=df.thread_id.nunique())
    sizes = df.groupby('thread_id').size()
    out['size_min'], out['size_max'] = int(sizes.min()), int(sizes.max())
    keep = sizes[(sizes >= 5) & (sizes <= 1400)].index
    d = df[df.thread_id.isin(keep)]
    out['threads'] = d.thread_id.nunique(); out['comments'] = len(d)
    ph_total = 0; depths = []; widths = []
    for tid, g in d.groupby('thread_id', sort=False):
        ids = set(g.comment_id)
        children = defaultdict(list); ph = set()
        for c, p in zip(g.comment_id, g.parent_id):
            if p != tid and p not in ids:          # parent missing -> placeholder node under the root
                ph.add(p)
            children[p].append(c)
        for p in ph: children[tid].append(p)
        ph_total += len(ph)
        level = defaultdict(int); depth = {tid: 0}; q = deque([tid]); maxd = 0
        while q:
            x = q.popleft()
            for ch in children.get(x, []):
                if ch in depth: continue
                depth[ch] = depth[x] + 1; level[depth[ch]] += 1; maxd = max(maxd, depth[ch]); q.append(ch)
        depths.append(maxd); widths.append(max(level.values()) if level else 0)
    out['placeholders'] = ph_total
    out['avg_depth'] = sum(depths)/len(depths); out['avg_width'] = sum(widths)/len(widths)
    return out

if __name__ == '__main__':
    print(stats(sys.argv[1]))
