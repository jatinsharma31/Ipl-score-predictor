
import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# =====================================================
# 1. LOAD DATASET
# =====================================================

df = pd.read_csv(
    "data/processed/ipl_training_data.csv",
    low_memory=False
)

print("Dataset loaded:", df.shape)

# =====================================================
# 2. SELECT FEATURES
# =====================================================

numeric_features = [
    "innings",
    "over_number",
    "current_score",
    "wickets_lost",
    "current_run_rate",
    "last_5_over_runs",
    "last_5_over_wickets"
]

categorical_features = [
    "batting_team",
    "bowling_team"
]

target = "total_score"

required = (
    numeric_features
    + categorical_features
    + [target, "match_id"]
)

missing = [
    col for col in required
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Missing columns: {missing}"
    )

# =====================================================
# 3. CLEAN DATA
# =====================================================

df["match_id"] = pd.to_numeric(
    df["match_id"],
    errors="coerce"
)

for col in numeric_features + [target]:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

for col in categorical_features:
    df[col] = df[col].astype("string").str.strip()

df = df.dropna(
    subset=required
).copy()

df = df[
    (df["current_score"] >= 0)
    & (df["wickets_lost"] >= 0)
    & (df["wickets_lost"] <= 10)
    & (df["total_score"] >= df["current_score"])
    & (df["current_run_rate"] >= 0)
]

df = df.reset_index(drop=True)

if df.empty:
    raise ValueError("No valid training records found.")

print("\nCleaned dataset:", df.shape)
print("Unique matches:", df["match_id"].nunique())

print("\nBatting teams:")
print(sorted(df["batting_team"].unique()))

print("\nBowling teams:")
print(sorted(df["bowling_team"].unique()))

# =====================================================
# 4. PREPARE INPUT AND TARGET
# =====================================================

all_features = numeric_features + categorical_features

X = df[all_features]
y = df[target]
groups = df["match_id"]

# =====================================================
# 5. SPLIT BY MATCH ID
# =====================================================

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

print(
    "Training matches:",
    groups.iloc[train_idx].nunique()
)

print(
    "Testing matches:",
    groups.iloc[test_idx].nunique()
)

# =====================================================
# 6. CREATE PREPROCESSING PIPELINES
# =====================================================

linear_preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric_features
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

rf_preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            SimpleImputer(strategy="median"),
            numeric_features
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

# =====================================================
# 7. INITIALIZE MODELS
# =====================================================

linear_model = Pipeline([
    ("preprocessor", linear_preprocessor),
    ("model", LinearRegression())
])

rf_model = Pipeline([
    ("preprocessor", rf_preprocessor),
    (
        "model",
        RandomForestRegressor(
            n_estimators=300,
            max_depth=15,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    )
])

# =====================================================
# 8. TRAIN AND EVALUATE
# =====================================================

models = {
    "Linear Regression": linear_model,
    "Random Forest": rf_model
}

results = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test, predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test, predictions
        )
    )

    r2 = r2_score(
        y_test, predictions
    )

    results[name] = {
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    }

    print(f"\n{name} Results")
    print("-------------------------")
    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2:   {r2:.4f}")

# =====================================================
# 9. MODEL COMPARISON
# =====================================================

comparison = pd.DataFrame(results).T

print("\n========== MODEL COMPARISON ==========")
print(comparison.round(3))

best_model_name = comparison["MAE"].idxmin()
best_model = models[best_model_name]

print("\nSelected Model:", best_model_name)

# =====================================================
# 10. SAVE TRAINED MODELS
# =====================================================

os.makedirs("models", exist_ok=True)

# Save evaluation metrics for the Streamlit dashboard
joblib.dump(
    {
        "results": results,
        "best_model_name": best_model_name
    },
    "models/model_metrics.pkl"
)

print("Evaluation metrics saved: models/model_metrics.pkl")

joblib.dump(
    linear_model,
    "models/linear_regression.pkl"
)

joblib.dump(
    rf_model,
    "models/random_forest.pkl"
)

joblib.dump(
    best_model,
    "models/best_model.pkl"
)

# Save model input information
joblib.dump(
    all_features,
    "models/model_features.pkl"
)

# =====================================================
# 11. FEATURE IMPORTANCE
# =====================================================

if best_model_name == "Random Forest":

    fitted_preprocessor = (
        best_model.named_steps["preprocessor"]
    )

    fitted_rf = best_model.named_steps["model"]

    transformed_names = (
        fitted_preprocessor.get_feature_names_out()
    )

    importance = pd.DataFrame({
        "Feature": transformed_names,
        "Importance": fitted_rf.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    print("\nTop 15 Feature Importances:")
    print(importance.head(15).round(4))

    joblib.dump(
        importance,
        "models/feature_importance.pkl"
    )

    print("\nFeature importance saved successfully!")
# =====================================================
# 12. FINAL SUMMARY
# =====================================================

print("\n====================================")
print("MODEL TRAINING COMPLETED")
print("====================================")

print("Best model:", best_model_name)
print("Model saved: models/best_model.pkl")
print("Input features:", all_features)

print("\nAll models saved successfully!")
