import pandas as pd
import numpy as np

def aggregate_vessel_features(df):
    features = []
    for mmsi, group in df.groupby('mmsi'):
        feats = {'mmsi': mmsi}
        feats['mean_speed'] = group['speed'].mean()
        feats['std_speed'] = group['speed'].std()
        feats['max_speed'] = group['speed'].max()
        feats['mean_course_change'] = group['course'].diff().abs().mean()
        feats['loitering_ratio'] = (group['speed'] < 2).mean()
        feats['mean_distance_from_shore'] = group['distance_from_shore'].mean()
        feats['mean_distance_from_port'] = group['distance_from_port'].mean()
        # Label: 1 if any point in group has is_fishing >= 0.5
        feats['is_fishing'] = int((group['is_fishing'] >= 0.5).any())
        features.append(feats)
    return pd.DataFrame(features)

files = [
    "trawlers.csv",
    "purse_seines.csv",
    "fixed_gear.csv",
    "pole_and_line.csv",
    "trollers.csv",
    "drifting_longlines.csv"
]

dfs = []
for f in files:
    print(f"Loading {f}...")
    temp = pd.read_csv(f"data/raw/{f}")
    temp = temp[temp['speed'].between(0, 30)]  
    dfs.append(temp)

df_combined = pd.concat(dfs, ignore_index=True)
print(f"\nTotal rows after filtering: {len(df_combined)}")
print(f"Unique vessels: {df_combined['mmsi'].nunique()}")

# creating a binary label (>=0.5 fishing)
df_combined['is_fishing_binary'] = (df_combined['is_fishing'] >= 0.5).astype(int)

# aggregate
vessel_df = aggregate_vessel_features(df_combined)
print(f"\nVessel-level feature matrix shape: {vessel_df.shape}")
print(vessel_df['is_fishing'].value_counts())
vessel_df.to_csv("data/processed/vessel_features.csv", index=False)