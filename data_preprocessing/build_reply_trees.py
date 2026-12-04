from pathlib import Path
from collections import deque
import pandas as pd
import json
import copy

def remove_users(node, usernames):
    """
    Remove comments written by selected users.
    Reattach their surviving descendants to the nearest
    surviving parent. Preserve placeholder nodes.
    """
    surviving_nodes = []

    for child in node["children"]:
        updated_children = remove_users(child, usernames)

        if child["author"] in usernames:
            # Remove this user's comment but keep its descendants.
            surviving_nodes.extend(updated_children)
        else:
            # Keep the node and update its children.
            child["children"] = updated_children
            surviving_nodes.append(child)

    return surviving_nodes


def calculate_depth_width(root):
    """
    Calculate depth and width for one reply tree.
    The submission root is level 0.
    Placeholder nodes count as structural nodes.
    """
    queue = deque([(root, 0)])
    level_counts = {}

    while queue:
        node, level = queue.popleft()

        level_counts[level] = level_counts.get(level, 0) + 1

        for child in node["children"]:
            queue.append((child, level + 1))

    depth = max(level_counts.keys())
    width = max(level_counts.values())

    return depth, width

# --------------------------------------------------
# Configuration
# --------------------------------------------------

subreddit = "funny"
year = 2017

clean_file = Path(
    f"data/clean/{subreddit}_{year}_final.csv"
)

authors_file = Path(
    f"data/clean/{subreddit}_{year}_post_authors_final.csv"
)

raw_file = (
    Path.home()
    / ".convokit"
    / "saved-corpora"
    / f"subreddit-{subreddit}"
    / "utterances.jsonl"
)

output_file = Path(
    f"data/clean/{subreddit}_{year}_thread_metrics.csv"
)

# Check that all required files exist.
for path in [clean_file, authors_file, raw_file]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

# Read original post authors.
authors_df = pd.read_csv(
    authors_file, dtype=str
).fillna("")

# Map each submission ID to its author.
post_authors = {
    row["thread_id"]: row["post_author"] or None
    for _, row in authors_df.iterrows()
}

print("Post authors loaded:", len(post_authors))

print("Clean CSV exists:", clean_file.exists())
print("Raw JSONL exists:", raw_file.exists())

print("Clean CSV path:", clean_file)
print("Raw JSONL path:", raw_file)



# Read the cleaned comments
comments = pd.read_csv(clean_file, dtype=str)

# Store comments using their comment ID
comment_nodes = {}

for _, row in comments.iterrows():
    comment_id = row["comment_id"]

    comment_nodes[comment_id] = {
        "comment_id": comment_id,
        "thread_id": row["thread_id"],
        "parent_id": row["parent_id"],
        "author": row["author"],
        "timestamp": row["timestamp"],
        "is_placeholder": False,
        "children": []
    }

print("Comments loaded:", len(comment_nodes))
print("Unique threads:", comments["thread_id"].nunique())



# Find parent IDs that are not in our cleaned comments
missing_parent_ids = set()

for node in comment_nodes.values():
    parent_id = node["parent_id"]
    thread_id = node["thread_id"]

    # The submission root is intentionally not in the comment CSV
    if parent_id != thread_id and parent_id not in comment_nodes:
        missing_parent_ids.add(parent_id)

print("Unique missing parent IDs:", len(missing_parent_ids))

# Store the original records for missing parent comments
missing_records = {}

print("Scanning the original JSONL file...")

with open(raw_file, "r", encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)

        comment_id = record.get("id")

        # Keep only records that are missing from our cleaned CSV
        if comment_id in missing_parent_ids:
            missing_records[comment_id] = record

print("Missing parent records recovered:", len(missing_records))
print("Missing parent records not found:",
      len(missing_parent_ids) - len(missing_records))

# Check whether each missing comment's parent is available
# in either the cleaned comments or the recovered records.

available_ids = set(comment_nodes) | set(missing_records)

missing_ancestors = set()

for comment_id, record in missing_records.items():
    parent_id = record.get("reply_to")
    thread_id = record.get("root")

    # The original submission is the root, not a missing comment
    if parent_id != thread_id and parent_id not in available_ids:
        missing_ancestors.add(parent_id)

print("Missing parent IDs needed by placeholders:",
      len(missing_ancestors))

# Recover additional ancestors until no more are found
attempted_ids = set()

while True:
    available_ids = set(comment_nodes) | set(missing_records)

    pending_ids = set()

    for record in missing_records.values():
        parent_id = record.get("reply_to")
        thread_id = record.get("root")

        if parent_id != thread_id and parent_id not in available_ids:
            pending_ids.add(parent_id)

    # Avoid repeatedly searching for IDs already checked
    pending_ids -= attempted_ids

    if not pending_ids:
        break

    print("Additional ancestors to recover:", len(pending_ids))

    new_records = {}

    with open(raw_file, "r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            comment_id = record.get("id")

            if comment_id in pending_ids:
                new_records[comment_id] = record

    missing_records.update(new_records)
    attempted_ids.update(pending_ids)

    print("Additional records recovered:", len(new_records))

# Final check
available_ids = set(comment_nodes) | set(missing_records)
unresolved_ids = set()

for record in missing_records.values():
    parent_id = record.get("reply_to")
    thread_id = record.get("root")

    if parent_id != thread_id and parent_id not in available_ids:
        unresolved_ids.add(parent_id)

print("\nTotal placeholder records:", len(missing_records))
print("Unresolved ancestor IDs:", len(unresolved_ids))

# Create placeholder nodes
for comment_id, record in missing_records.items():

    comment_nodes[comment_id] = {
        "comment_id": comment_id,
        "thread_id": record["root"],
        "parent_id": record["reply_to"],
        "author": None,
        "timestamp": record.get("timestamp"),
        "is_placeholder": True,
        "children": []
    }


# Create the original submission roots
trees = {}

for node in comment_nodes.values():
    thread_id = node["thread_id"]

    if thread_id not in trees:
        trees[thread_id] = {
            "comment_id": thread_id,
            "thread_id": thread_id,
            "parent_id": None,
            "author": post_authors.get(thread_id),
            "is_placeholder": False,
            "is_submission": True,
            "children": []
        }
# Connect every comment or placeholder to its parent
for comment_id, node in comment_nodes.items():

    parent_id = node["parent_id"]

    if parent_id == node["thread_id"]:
        parent = trees[node["thread_id"]]
    else:
        parent = comment_nodes[parent_id]

    parent["children"].append(node)


print("\nReply trees constructed:", len(trees))
print("Actual comments:", len(comments))
print("Placeholder nodes:", len(missing_records))

# Check that every node has a valid parent
missing_parent_links = 0
wrong_thread_links = 0

for comment_id, node in comment_nodes.items():

    parent_id = node["parent_id"]
    thread_id = node["thread_id"]

    # Parent is neither the submission nor an available comment
    if parent_id != thread_id and parent_id not in comment_nodes:
        missing_parent_links += 1

    # Parent belongs to a different thread
    elif parent_id != thread_id:
        parent = comment_nodes[parent_id]

        if parent["thread_id"] != thread_id:
            wrong_thread_links += 1


# Check which nodes can be reached from the submission roots
visited = set()
stack = list(trees.values())

while stack:
    node = stack.pop()
    node_id = node["comment_id"]

    if node_id in visited:
        continue

    visited.add(node_id)

    for child in node["children"]:

        # Check that the child's parent ID matches this node
        if child["parent_id"] != node_id:
            print("Incorrect parent-child connection:", child["comment_id"])

        stack.append(child)


# Identify comments and placeholders not reached from a root
unreachable_nodes = set(comment_nodes) - visited

print("\n--- Tree Validation ---")
print("Missing parent links:", missing_parent_links)
print("Wrong thread links:", wrong_thread_links)
print("Nodes reachable from roots:", len(visited))
print("Unreachable comment/placeholder nodes:", len(unreachable_nodes))

from collections import deque

thread_metrics = []

for thread_id, root in trees.items():

    # Start at the original submission, at level 0
    queue = deque([(root, 0)])

    level_counts = {}
    actual_comments = 0
    placeholder_count = 0

    while queue:
        node, level = queue.popleft()

        # Count nodes at each level
        level_counts[level] = level_counts.get(level, 0) + 1

        if node.get("is_submission"):
            pass
        elif node["is_placeholder"]:
            placeholder_count += 1
        else:
            actual_comments += 1

        # Visit all replies
        for child in node["children"]:
            queue.append((child, level + 1))

    # Longest path from the submission to a leaf
    depth = max(level_counts.keys())

    # Largest number of nodes at any level
    width = max(level_counts.values())

    thread_metrics.append({
        "thread_id": thread_id,
        "depth": depth,
        "width": width,
        "actual_comments": actual_comments,
        "placeholder_nodes": placeholder_count,
        "total_nodes": sum(level_counts.values())
    })


# Convert results into a DataFrame
metrics_df = pd.DataFrame(thread_metrics)

# Calculate averages
print("\n--- Thread Metrics ---")
print("Threads measured:", len(metrics_df))
print("Average depth:", metrics_df["depth"].mean())
print("Average width:", metrics_df["width"].mean())
print("Maximum depth:", metrics_df["depth"].max())
print("Maximum width:", metrics_df["width"].max())

# Save results
metrics_df.to_csv(output_file, index=False)

print("\nMetrics saved to:", output_file)

# --------------------------------------------------
# User Removal Experiment
# --------------------------------------------------

# Replace this with the usernames selected by your group.
users_to_remove = set()

if not users_to_remove:
    print("\nNo users selected yet.")
    print("Add the selected usernames before running the experiment.")

else:
    print("\n--- User Removal Experiment ---")
    print("Users selected for removal:", len(users_to_remove))

    # Make an independent copy of the original trees.
    experiment_trees = copy.deepcopy(trees)

    # Remove the selected users from every thread.
    for root in experiment_trees.values():
        root["children"] = remove_users(root, users_to_remove)

    # Recalculate depth and width for every thread.
    experiment_metrics = []

    for thread_id, root in experiment_trees.items():
        depth, width = calculate_depth_width(root)

        experiment_metrics.append({
            "thread_id": thread_id,
            "depth": depth,
            "width": width
        })

    experiment_df = pd.DataFrame(experiment_metrics)

    print("Threads measured:", len(experiment_df))
    print("Average depth after removal:",
          experiment_df["depth"].mean())
    print("Average width after removal:",
          experiment_df["width"].mean())
    print("Maximum depth after removal:",
          experiment_df["depth"].max())
    print("Maximum width after removal:",
          experiment_df["width"].max())

    # Save the experiment results separately.
    experiment_output = Path(
        "data/clean/toronto_2017_removal_metrics.csv"
    )

    experiment_df.to_csv(experiment_output, index=False)

    print("\nRemoval metrics saved to:", experiment_output)