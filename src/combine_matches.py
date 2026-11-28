
import pandas as pd
import glob
import os

# Locate all ball-by-ball match CSV files
files = glob.glob("data/raw/*.csv")

match_files = [
    file for file in files
    if not file.endswith("_info.csv")
]

print("Total match files found:", len(match_files))

# Store individual match datasets
all_matches = []

for file in match_files:

    df = pd.read_csv(file)

    # Extract match ID from filename
    match_id = os.path.basename(file).replace(".csv", "")

    # Add match identifier
    df["match_id"] = match_id

    all_matches.append(df)

# Combine all matches
master_df = pd.concat(all_matches, ignore_index=True)

# Save combined dataset
os.makedirs("data/processed", exist_ok=True)

master_df.to_csv(
    "data/processed/ipl_master.csv",
    index=False
)

print("\nMaster dataset created successfully!")

print("\nDataset shape:")
print(master_df.shape)

print("\nUnique matches:")
print(master_df["match_id"].nunique())

print("\nAvailable columns:")
print(master_df.columns.tolist())

print("\nFirst five rows:")
print(master_df.head())

print("\nSaved to data/processed/ipl_master.csv")
