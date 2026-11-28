
import pandas as pd
import numpy as np
import os

# =====================================================
# 1. LOAD DATA
# =====================================================

df = pd.read_csv(
    "data/processed/ipl_master.csv",
    low_memory=False
)

df.columns = df.columns.str.strip()

print("Original dataset shape:", df.shape)

# =====================================================
# 2. CLEAN MATCH IDs
# =====================================================

df["match_id"] = pd.to_numeric(
    df["match_id"],
    errors="coerce"
)

df = df[df["match_id"].notna()].copy()
df["match_id"] = df["match_id"].astype("int64")

print("Valid individual matches:", df["match_id"].nunique())
print("Rows after cleaning:", len(df))

# =====================================================
# 3. VERIFY REQUIRED COLUMNS
# =====================================================

required_columns = [
    "match_id",
    "innings",
    "ball",
    "runs_off_bat",
    "extras",
    "batting_team",
    "bowling_team",
    "wides",
    "noballs",
    "player_dismissed"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

# =====================================================
# 4. CLEAN DATA TYPES
# =====================================================

df["innings"] = pd.to_numeric(
    df["innings"], errors="coerce"
)

df["ball"] = pd.to_numeric(
    df["ball"], errors="coerce"
)

numeric_columns = [
    "runs_off_bat",
    "extras",
    "wides",
    "noballs"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(
        df[col], errors="coerce"
    ).fillna(0)

df = df.dropna(
    subset=[
        "innings",
        "ball",
        "batting_team",
        "bowling_team"
    ]
)

df["innings"] = df["innings"].astype(int)

# =====================================================
# 5. SORT DELIVERY DATA
# =====================================================

df = df.sort_values(
    ["match_id", "innings", "ball"]
).copy()

# =====================================================
# 6. FEATURE ENGINEERING AT DELIVERY LEVEL
# =====================================================

df["total_runs"] = (
    df["runs_off_bat"] + df["extras"]
)

# Legal deliveries
df["legal_ball"] = ~(
    df["wides"].gt(0)
    | df["noballs"].gt(0)
)

# Wickets
df["wicket"] = (
    df["player_dismissed"]
    .notna()
    .astype(int)
)

# Over number
df["over_number"] = (
    np.floor(df["ball"]).astype(int) + 1
)

# Keep first two innings
df = df[
    df["innings"].isin([1, 2])
].copy()

# =====================================================
# 7. AGGREGATE DELIVERIES INTO OVERS
# =====================================================

overs = df.groupby(
    [
        "match_id",
        "innings",
        "batting_team",
        "bowling_team",
        "over_number"
    ],
    as_index=False
).agg(
    runs_in_over=("total_runs", "sum"),
    wickets_in_over=("wicket", "sum"),
    legal_balls_in_over=("legal_ball", "sum")
)

# =====================================================
# 8. CALCULATE MATCH SITUATION
# =====================================================

group_columns = [
    "match_id",
    "innings",
    "batting_team",
    "bowling_team"
]

group = overs.groupby(group_columns)

overs["current_score"] = (
    group["runs_in_over"].cumsum()
)

overs["wickets_lost"] = (
    group["wickets_in_over"].cumsum()
)

overs["balls_bowled"] = (
    group["legal_balls_in_over"].cumsum()
)

overs["overs_completed"] = (
    overs["balls_bowled"] / 6
)

overs["current_run_rate"] = (
    overs["current_score"]
    / overs["overs_completed"]
)

# =====================================================
# 9. RECENT PERFORMANCE (LAST 5 OVERS)
# =====================================================

overs["last_5_over_runs"] = (
    overs.groupby(group_columns)["runs_in_over"]
    .transform(
        lambda x: x.rolling(
            5, min_periods=1
        ).sum()
    )
)

overs["last_5_over_wickets"] = (
    overs.groupby(group_columns)["wickets_in_over"]
    .transform(
        lambda x: x.rolling(
            5, min_periods=1
        ).sum()
    )
)

# =====================================================
# 10. CALCULATE FINAL INNINGS SCORE
# =====================================================

final_scores = (
    overs.groupby(group_columns)["runs_in_over"]
    .sum()
    .reset_index(name="total_score")
)

# =====================================================
# 11. CREATE FINAL TRAINING DATASET
# =====================================================

features = overs.merge(
    final_scores,
    on=group_columns,
    how="left"
)

# Use prediction points after at least 5 overs
features = features[
    features["over_number"] >= 5
].copy()

# Remove invalid values
features = features.replace(
    [np.inf, -np.inf], np.nan
)

features = features.dropna()

# =====================================================
# 12. SAVE PROCESSED DATA
# =====================================================

os.makedirs(
    "data/processed",
    exist_ok=True
)

features.to_csv(
    "data/processed/ipl_training_data.csv",
    index=False
)

# =====================================================
# 13. DISPLAY RESULTS
# =====================================================

print("\nFeature engineering completed!")

print("\nTraining dataset shape:")
print(features.shape)

print("\nFeatures created:")
print(features.columns.tolist())

print("\nTeam information:")
print(
    features[
        ["batting_team", "bowling_team"]
    ].drop_duplicates().head(10)
)

print("\nSample records:")
print(features.head())

print("\nTarget variable statistics:")
print(features["total_score"].describe())

print("\nSaved successfully:")
print("data/processed/ipl_training_data.csv")
