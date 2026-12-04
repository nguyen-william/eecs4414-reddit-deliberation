import json
import os
from datetime import datetime, timezone
from collections import Counter

input_path = os.path.expanduser(
    "~/.convokit/saved-corpora/subreddit-toronto/utterances.jsonl"
)

patterns = Counter()
examples = {}

with open(input_path, "r", encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)

        timestamp = record.get("timestamp")
        if timestamp is None:
            continue

        year = datetime.fromtimestamp(
            timestamp, tz=timezone.utc
        ).year

        if year != 2017:
            continue

        same_as_root = record.get("id") == record.get("root")
        no_parent = record.get("reply_to") is None

        key = (same_as_root, no_parent)
        patterns[key] += 1

        if key not in examples:
            examples[key] = record

print("2017 RECORD PATTERNS")
print("--------------------")

for key, count in patterns.items():
    same_as_root, no_parent = key

    print(
        f"id == root: {same_as_root}, "
        f"reply_to is None: {no_parent} "
        f"=> {count:,} records"
    )

print("\nEXAMPLES")
print("--------")

for key, record in examples.items():
    print({
        "id": record.get("id"),
        "root": record.get("root"),
        "reply_to": record.get("reply_to"),
        "user": record.get("user"),
        "text": record.get("text", "")[:100]
    })