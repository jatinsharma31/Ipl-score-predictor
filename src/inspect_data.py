import pandas as pd
import glob

files = glob.glob("data/raw/*.csv")

match_files = [
    f for f in files
    if not f.endswith("_info.csv")
]

df = pd.read_csv(match_files[0])

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())