
import pandas as pd

# --------------------------------------------------
# Configuration
# --------------------------------------------------

subreddit =  "soccer"
year = 2017

comments_input = f"data/clean/{subreddit}_{year}_comments.csv"
comments_output = f"data/clean/{subreddit}_{year}_final.csv"

authors_input = f"data/clean/{subreddit}_{year}_post_authors.csv"
authors_output = f"data/clean/{subreddit}_{year}_post_authors_final.csv"

# --------------------------------------------------
# Step 1: Read the comments
# --------------------------------------------------

df = pd.read_csv(comments_input, dtype=str)

print("Comments loaded:", len(df))


# --------------------------------------------------
# Step 2: Count comments in each thread
# --------------------------------------------------

thread_counts = df["thread_id"].value_counts()

# Keep threads containing 5 to 1,400 usable comments.
valid_threads = thread_counts[
    (thread_counts >= 5) &
    (thread_counts <= 1400)
].index

print("Qualifying threads:", len(valid_threads))


# --------------------------------------------------
# Step 3: Filter comments
# --------------------------------------------------

filtered_df = df[
    df["thread_id"].isin(valid_threads)
].copy()

filtered_df.to_csv(comments_output, index=False)


# --------------------------------------------------
# Step 4: Filter post authors
# --------------------------------------------------

authors_df = pd.read_csv(authors_input, dtype=str)

filtered_authors = authors_df[
    authors_df["thread_id"].isin(valid_threads)
].copy()

filtered_authors.to_csv(authors_output, index=False)


# --------------------------------------------------
# Step 5: Print summary
# --------------------------------------------------

print("\n--- Thread Filtering Summary ---")

print("Comments before filtering:", len(df))
print("Threads before filtering:", df["thread_id"].nunique())

print("Qualifying threads:", len(valid_threads))
print("Comments after filtering:", len(filtered_df))

print("\nPost-author records before filtering:", len(authors_df))
print("Post-author records after filtering:", len(filtered_authors))

print("\nComments saved to:", comments_output)
print("Post authors saved to:", authors_output)
