import pandas as pd

path = "data/clean/toronto_2017_final.csv"

df = pd.read_csv(path, dtype=str)

print("TOTAL COMMENTS:", len(df))
print("UNIQUE COMMENT IDs:", df["comment_id"].nunique())
print("DUPLICATE COMMENT IDs:", df["comment_id"].duplicated().sum())
print("UNIQUE THREADS:", df["thread_id"].nunique())

print("\nMISSING VALUES")
print(df.isnull().sum())

# Separate comments with and without parent IDs
has_parent = df[df["parent_id"].notna()].copy()

comment_ids = set(df["comment_id"])

missing = has_parent[
    ~has_parent["parent_id"].isin(comment_ids)
].copy()

missing_submission = missing[
    missing["parent_id"] == missing["thread_id"]
]

missing_other = missing[
    missing["parent_id"] != missing["thread_id"]
]

print("\nPARENT RELATIONSHIPS")
print("Comments with parent IDs:", len(has_parent))
print("Missing parent references:", len(missing))
print("Missing parent equals thread ID:", len(missing_submission))
print("Missing parent is not thread ID:", len(missing_other))
print(
    "Unique missing parent IDs:",
    missing["parent_id"].nunique()
)

# Check whether existing parents belong to the same thread
parent_to_thread = df.set_index("comment_id")["thread_id"]

existing = has_parent[
    has_parent["parent_id"].isin(comment_ids)
].copy()

existing["parent_thread_id"] = (
    existing["parent_id"].map(parent_to_thread)
)

wrong_thread = existing[
    existing["thread_id"] != existing["parent_thread_id"]
]

print("\nCROSS-THREAD PARENT REFERENCES:", len(wrong_thread))

print("\nEXAMPLES OF MISSING NON-SUBMISSION PARENTS")
print(
    missing_other[
        ["comment_id", "thread_id", "parent_id", "author"]
    ].head(10).to_string(index=False)
)