import pandas as pd

# Load only first 100,000 rows to test
df = pd.read_csv("data/raw/trawlers.csv")   # full file
print(df.columns)
print(df.head())

print(df['is_fishing'].value_counts())