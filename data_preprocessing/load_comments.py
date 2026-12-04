import os
import json
import pandas as pd
from datetime import datetime, timezone

# --------------------------------------------------
# Configuration
# --------------------------------------------------

subreddit = "funny"
year = 2017

input_path = os.path.expanduser(
    f"~/.convokit/saved-corpora/subreddit-{subreddit}/utterances.jsonl"
)

output_dir = "data/clean"
os.makedirs(output_dir, exist_ok=True)

comments_output = os.path.join(
    output_dir, f"{subreddit}_{year}_comments.csv"
)

authors_output = os.path.join(
    output_dir, f"{subreddit}_{year}_post_authors.csv"
)

if not os.path.exists(input_path):
    raise FileNotFoundError(
        f"Corpus not found: {input_path}"
    )
# --------------------------------------------------
# Step 1: Find submissions created in 2017
# --------------------------------------------------

thread_ids = set()
post_authors = []

print("Scanning submissions...")

with open(input_path, "r", encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)

        # Original submissions have id == root.
        if record.get("id") != record.get("root"):
            continue

        timestamp = record.get("timestamp")

        if timestamp is None:
            continue

        date = datetime.fromtimestamp(
            timestamp, tz=timezone.utc
        )

        # Select submissions created in 2017.
        if date.year != year:
            continue

        thread_id = record.get("id")

        if not thread_id:
            continue

        thread_ids.add(thread_id)

        post_authors.append({
            "thread_id": thread_id,
            "post_author": record.get("user")
        })


print("2017 submissions found:", len(thread_ids))


# --------------------------------------------------
# Step 2: Collect comments from those submissions
# --------------------------------------------------

comments = []

deleted_authors = 0
total_comments = 0

print("\nScanning comments from 2017 submission threads...")

with open(input_path, "r", encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)

        thread_id = record.get("root")
        comment_id = record.get("id")

        # Keep only records belonging to selected threads.
        if thread_id not in thread_ids:
            continue

        # Exclude the original submission itself.
        if comment_id == thread_id:
            continue

        total_comments += 1

        author = record.get("user")

        # Exclude deleted or missing authors.
        if not author or author == "[deleted]":
            deleted_authors += 1
            continue

        comments.append({
            "comment_id": comment_id,
            "thread_id": thread_id,
            "parent_id": record.get("reply_to"),
            "author": author,
            "timestamp": record.get("timestamp")
        })


# --------------------------------------------------
# Step 3: Save both CSV files
# --------------------------------------------------

comments_df = pd.DataFrame(comments)

comments_df.to_csv(comments_output, index=False)

authors_df = pd.DataFrame(post_authors)

authors_df.to_csv(authors_output, index=False)


# --------------------------------------------------
# Step 4: Print summary
# --------------------------------------------------

print("\n--- Data Collection Summary ---")

print("2017 submissions:", len(thread_ids))
print("Comments belonging to selected threads:", total_comments)
print("Deleted/missing comment authors:", deleted_authors)
print("Usable comments:", len(comments_df))
print("Unique threads with usable comments:",
      comments_df["thread_id"].nunique())

print("\nPost authors saved:", len(authors_df))

print("\nComments saved to:", comments_output)
print("Post authors saved to:", authors_output)