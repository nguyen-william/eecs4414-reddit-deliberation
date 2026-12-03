import time
import argparse

import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt

KNOWN_BOTS = {"AutoModerator", "WikiTextBot", "_Coffeebot", "sneakpeekbot", "youtubefactsbot",
              "HelperBot_", "imguralbumbot", "GoodBot_BadBot"}

def load_comments(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"comment_id": str, "thread_id": str, "parent_id": str, "author": str})
    df = df.dropna(subset=["comment_id", "parent_id", "author"])
    # df = df[df["actor"] != "[deleted]"]
    return df

def build_discussion_layer_with_actor(comments: pd.DataFrame, drop_bots: bool = True) -> dict[nx.DiGraph]:
    df = comments[~comments["author"].isin(KNOWN_BOTS)] if drop_bots else comments

    graphs: dict[str, nx.DiGraph] = {}
    for comment_id, parent_id, thread_id, actor in zip(df["comment_id"], df["parent_id"], df["thread_id"], df["author"]):

        if thread_id not in graphs:
            graphs[thread_id] = nx.DiGraph(thread_id=thread_id, actor=None)
        graphs[thread_id].add_edge(parent_id, comment_id)
        graphs[thread_id].add_node(comment_id, thread_id=thread_id, actor=actor)

    return graphs

def find_measures(G: nx.DiGraph) -> tuple[int]:
    """
    Parameters:
        G: Forest of directed trees to find dyadic measures
    
    Returns:
        tot_num: Total number of dyadic conversations in post represented by <G>
        tot_len: Average length of dyadic conversations in post represented by <G>
    """

    def _dfs(G: nx.DiGraph, node: str, parent: str = "", grandparent: str = "", curr_len: int = 0):
        """
        Parameters: 
            G: A directed tree
            node: Currently accessed node
            parent: The parent of <node>
            grandparent: Ancestor node two levels above <node>
            curr_len: Current length of alternating sequence

        Returns:
            tot_num = Total number of maximal dyadic sequences along the simple path from head to <node>
            tot_len = Total length of dyadic sequences along the simple path from head to <node>
        """
        tot_len = tot_num = 0
        children = set(G.neighbors(node))

        # Alternating sequences MUST have at least 3 nodes
        if grandparent:
            # Non-leaf node case, maximal chain reached when chain breaks at <node>
            if node_data[grandparent] != node_data[node] and curr_len >= 3:
                tot_len += curr_len
                tot_num += 1
                curr_len = 2    
            # Leaf node case, 
            elif not children and node_data[grandparent] == node_data[node]:
                tot_len += curr_len
                tot_num += 1

        for child in children:
            found_num, found_len = _dfs(G, child, node, parent, curr_len + 1)
            tot_len += found_len
            tot_num += found_num

        return tot_num, tot_len

    tot_len = tot_num = 0
    node_data = nx.get_node_attributes(G, "actor")
    roots = {rootnode for rootnode, indegree in G.in_degree if indegree == 0}
    for root in roots:
        found_num, found_len = _dfs(G, root)
        tot_len += found_len
        tot_num += found_num

    return tot_num, tot_len

def build_dyadic_network(graphs: list[nx.DiGraph]) -> nx.Graph:
    """
    Parameters:
        graphs: A list of forests of directed trees
    
    Returns:
        dyadic_network: A weighted undirected graph induced by <graphs>, where nodes are actors and edges represent the \
        existence of dyadic conversation between two actors. Edges have attributes {num, len}, <num> is the number of \
        dyadic conversations and <len> is the total length of all dyadic conversations.
    """

    def _dfs(G: nx.DiGraph, node: str, parent: str = "", grandparent: str = "", curr_len: int = 0) -> None:
        """
        Parameters: 
            G: A directed tree
            node: Currently accessed node
            parent: The parent of <node>
            grandparent: Ancestor node two levels above <node>
            curr_len: Current length of alternating sequence
        """
        children = set(G.neighbors(node))

        # Alternating sequences MUST have at least 3 nodes
        # Some comments are made in reply to another that is not recorded in data set, so no actor information
        if grandparent and grandparent in node_data:
            add_edge = False
            temp_len = curr_len
            # Non-leaf node case, maximal chain reached when chain breaks at <node>
            if node_data[grandparent] != node_data[node] and curr_len >= 3:
                add_edge = True
                curr_len = 2    
            # Leaf node case, 
            elif not children and node_data[grandparent] == node_data[node]:
                add_edge = True

            if add_edge:
                if dyadic_network.has_edge(node_data[grandparent], node_data[parent]):
                    dyadic_network[node_data[grandparent]][node_data[parent]]["num"] += 1
                    dyadic_network[node_data[grandparent]][node_data[parent]]["len"] += temp_len
                else:
                    dyadic_network.add_edge(node_data[grandparent], node_data[parent], num=1, len=temp_len)

        for child in children:
            _dfs(G, child, node, parent, curr_len + 1)

    dyadic_network = nx.Graph()
    for G in graphs.values():
        node_data = nx.get_node_attributes(G, "actor")
        roots = {rootnode for rootnode, indegree in G.in_degree if indegree == 0}
        for root in roots:
            _dfs(G, root)

    return dyadic_network

# -------------------------------------------

def find_total_weightage(G: nx.Graph) -> tuple[int]:
    """
    Parameters
        G: A graph with edge data {num, len}

    Returns
        tot_num: total number of all dyadic conversations in G
        tot_len: total length of all dyadic conversations in G
    """

    tot_len = tot_num = 0

    for u, v, data in G.edges(data=True):
        tot_len += data["len"]
        tot_num += data["num"]

    return tot_num, tot_len


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build discussion and dyadic graphs")
    ap.add_argument("--csv", required=True,
                    help="csv file, named <subreddit>_2017_final.txt.")
    args = ap.parse_args()

    graphs, rows = {}, []
    # arg = "soccer=soccer_2017_final.csv"
    path = args.csv
    start = time.time()
    posts_path = path.replace("_final.csv", "_dyadic_final.csv")
    print("Building discussion layer...")
    graphs = build_discussion_layer_with_actor(load_comments(path), False)

    print("Number of posts: ", len(graphs))
    print(f"Done in: {time.time() - start:.2f}\n")

    start = time.time()
    print("Building dyadic network...")
    dyadic_network = build_dyadic_network(graphs)

    print("Number of actor nodes: ", dyadic_network.number_of_nodes())
    print(f"Done in: {time.time() - start:.2f}\n")

    with open(posts_path.replace(".csv", ".txt"), "wb") as f:
        nx.write_edgelist(dyadic_network, f, data=True)

    # G = nx.read_edgelist("toronto_2017_dyadic_final.txt")
    # a, b = find_total_weightage(G)

    # print(f"Total num: {a}\tTotal len: {b}")

    # nx.draw(dyadic_network)
    # plt.savefig(f"dyad_{path}.png")

    # for graph in graphs.values():
    #     nx.draw(graph, pos=nx.spring_layout(graph, seed=1), with_labels=True)
    #     plt.savefig("test.png")
    #     break