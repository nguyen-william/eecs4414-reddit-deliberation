import pandas as pd

path = "data/clean/toronto_final.csv"

print("Loading cleaned Toronto data...", flush=True)

df = pd.read_csv(path)

print("\nBasic information")
print("-----------------")
print("Total comments:", len(df))
print("Unique comment IDs:", df["comment_id"].nunique())
print("Unique threads:", df["thread_id"].nunique())

# Check duplicate comment IDs
duplicates = df["comment_id"].duplicated().sum()

print("\nDuplicate comment IDs:", duplicates)

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check parent relationships
comment_ids = set(df["comment_id"].astype(str))

parents = df["parent_id"].dropna().astype(str)

missing_parents = parents[~parents.isin(comment_ids)]

print("\nParent relationship check")
print("-------------------------")
print("Comments with parent IDs:", len(parents))
print("Parent IDs not found in cleaned comments:",
      len(missing_parents))

print("\nExample missing parent IDs:")
print(missing_parents.head(10).tolist())

print("\nValidation finished!")