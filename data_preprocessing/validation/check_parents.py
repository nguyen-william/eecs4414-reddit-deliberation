import pandas as pd

df = pd.read_csv(
    "data/clean/toronto_final.csv",
    dtype=str
)

# Comments whose parent is missing from our cleaned dataset
comment_ids = set(df["comment_id"])

has_parent = df[df["parent_id"].notna()]

missing = has_parent[
    ~has_parent["parent_id"].isin(comment_ids)
].copy()

# Check whether missing parent is actually the thread root
missing_root = missing[
    missing["parent_id"] == missing["thread_id"]
]

missing_other = missing[
    missing["parent_id"] != missing["thread_id"]
]

print("TOTAL MISSING PARENT REFERENCES")
print(len(missing))

print("\nMISSING PARENT EQUALS THREAD ID")
print(len(missing_root))

print("\nMISSING PARENT IS NOT THREAD ID")
print(len(missing_other))

print("\nUNIQUE MISSING PARENT IDs")
print(missing["parent_id"].nunique())

print("\nEXAMPLES OF MISSING PARENTS NOT EQUAL TO THREAD ID")
print(
    missing_other[
        ["comment_id", "thread_id", "parent_id", "author"]
    ].head(10).to_string(index=False)
)

# Check whether parents that exist belong to the same thread
parent_threads = df.set_index("comment_id")["thread_id"]

existing = has_parent[
    has_parent["parent_id"].isin(comment_ids)
].copy()

existing["parent_thread_id"] = (
    existing["parent_id"].map(parent_threads)
)

wrong_thread = existing[
    existing["thread_id"] != existing["parent_thread_id"]
]

print("\nPARENT REFERENCES TO COMMENTS IN OTHER THREADS")
print(len(wrong_thread))