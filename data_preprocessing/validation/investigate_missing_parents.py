import json
import os
import pandas as pd
from datetime import datetime, timezone
from collections import Counter

csv_path = "data/clean/toronto_2017_final.csv"

jsonl_path = os.path.expanduser(
    "~/.convokit/saved-corpora/subreddit-toronto/utterances.jsonl"
)

df = pd.read_csv(csv_path, dtype=str)

# Find missing parents that are not original submissions
comment_ids = set(df["comment_id"])

missing = df[
    ~df["parent_id"].isin(comment_ids)
    & (df["parent_id"] != df["thread_id"])
]

target_ids = set(missing["parent_id"])

print("Unique missing non-submission parent IDs:", len(target_ids))

# Search for these IDs in the original downloaded corpus
found = {}
with open(jsonl_path, "r", encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)

        if record.get("id") in target_ids:
            found[record["id"]] = record

print("Missing parent IDs found in raw corpus:", len(found))
print("Missing parent IDs not found in raw corpus:", len(target_ids - set(found)))

# Classify the parents found in the raw corpus
categories = Counter()

for record in found.values():
    author = record.get("user")
    timestamp = record.get("timestamp")

    if timestamp is not None:
        year = datetime.fromtimestamp(
            timestamp, tz=timezone.utc
        ).year
    else:
        year = None

    if not author or author == "[deleted]":
        category = "Deleted/missing author"
    elif year != 2017:
        category = "Outside 2017"
    else:
        category = "2017, author available"

    categories[category] += 1

print("\nCLASSIFICATION OF FOUND PARENTS")
for category, count in categories.items():
    print(f"{category}: {count}")

print("\nEXAMPLES")
for comment_id, record in list(found.items())[:10]:
    print({
        "id": comment_id,
        "root": record.get("root"),
        "reply_to": record.get("reply_to"),
        "author": record.get("user"),
        "year": (
            datetime.fromtimestamp(
                record["timestamp"], tz=timezone.utc
            ).year
            if record.get("timestamp") is not None
            else None
        )
    })