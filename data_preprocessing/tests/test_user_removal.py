
from collections import deque
import copy

def print_tree(node, level=0):
    """Print the tree structure."""
    print("  " * level + node["comment_id"])

    for child in node["children"]:
        print_tree(child, level + 1)


def remove_user(node, username):
    """
    Remove all comments written by a particular user.

    The function returns a list because removing a node
    may cause its children to be reattached to its parent.
    """
    surviving_nodes = []

    for child in node["children"]:
        # First, recursively update this child's descendants.
        updated_children = remove_user(child, username)

        if child["author"] == username:
            # Remove this comment, but keep its updated descendants.
            surviving_nodes.extend(updated_children)
        else:
            # Keep this node and attach its updated children.
            child["children"] = updated_children
            surviving_nodes.append(child)

    return surviving_nodes

def remove_users(node, usernames):
    """
    Remove comments written by multiple users.
    Reattach surviving descendants to the nearest surviving parent.
    """
    surviving_nodes = []

    for child in node["children"]:
        # First, process the child's descendants.
        updated_children = remove_users(child, usernames)

        if child["author"] in usernames:
            # Remove this comment and keep its surviving descendants.
            surviving_nodes.extend(updated_children)
        else:
            # Keep this comment and update its children.
            child["children"] = updated_children
            surviving_nodes.append(child)

    return surviving_nodes

def calculate_depth_width(root):
    """
    Calculate the depth and width of a reply tree.

    Depth = maximum distance from the submission root.
    Width = maximum number of nodes at any level.
    """

    queue = deque([(root, 0)])
    level_counts = {}

    while queue:
        node, level = queue.popleft()

        # Count this node at its current level.
        level_counts[level] = level_counts.get(level, 0) + 1

        # Visit its children at the next level.
        for child in node["children"]:
            queue.append((child, level + 1))

    depth = max(level_counts.keys())
    width = max(level_counts.values())

    return depth, width

# --------------------------------------------------
# 1. Create a small example tree
# --------------------------------------------------

tree = {
    "comment_id": "submission",
    "author": None,
    "is_placeholder": False,
    "children": [
        {
            "comment_id": "A",
            "author": "Alice",
            "is_placeholder": False,
            "children": [
                {
                    "comment_id": "B",
                    "author": "Bob",
                    "is_placeholder": False,
                    "children": [
                        {
                            "comment_id": "P1",
                            "author": None,
                            "is_placeholder": True,
                            "children": [
                                {
                                    "comment_id": "C",
                                    "author": "Charlie",
                                    "is_placeholder": False,
                                    "children": []
                                }
                            ]
                        },
                        {
                            "comment_id": "D",
                            "author": "David",
                            "is_placeholder": False,
                            "children": []
                        },
                        {
                            "comment_id": "E",
                            "author": "Emma",
                            "is_placeholder": False,
                            "children": []
                        }
                    ]
                }
            ]
        }
    ]
}


# Keep the original tree unchanged.
original_tree = copy.deepcopy(tree)

# Experiment 1: Remove Bob.
experiment_5 = copy.deepcopy(original_tree)

experiment_5["children"] = remove_users(
    experiment_5, {"Bob"}
)

# Experiment 2: Remove Bob and Charlie.
experiment_10 = copy.deepcopy(original_tree)

experiment_10["children"] = remove_users(
    experiment_10, {"Bob", "Charlie"}
)

# Print the original tree.
print("Original tree:")
print_tree(original_tree)

# Print Experiment 1.
print("\nExperiment 1: Remove Bob")
print_tree(experiment_5)

depth, width = calculate_depth_width(experiment_5)
print("Depth:", depth)
print("Width:", width)

# Print Experiment 2.
print("\nExperiment 2: Remove Bob and Charlie")
print_tree(experiment_10)

depth, width = calculate_depth_width(experiment_10)
print("Depth:", depth)
print("Width:", width)

# Confirm the original tree was not modified.
print("\nOriginal tree after both experiments:")
print_tree(original_tree)