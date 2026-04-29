import pandas as pd
import numpy as np

def aggregate_vessel_features(df):
    features = []
    for mmsi, group in df.groupby('mmsi'):
        # Basic stats
        feats = {'mmsi': mmsi}
        feats['mean_speed'] = group['speed'].mean()
        feats['std_speed'] = group['speed'].std()
        feats['max_speed'] = group['speed'].max()
        feats['mean_course_change'] = group['course'].diff().abs().mean()
        feats['loitering_ratio'] = (group['speed'] < 2).mean()
        feats['mean_distance_from_shore'] = group['distance_from_shore'].mean()
        feats['mean_distance_from_port'] = group['distance_from_port'].mean()
        
        feats['is_fishing'] = int((group['is_fishing'] > 0).any())
        
        features.append(feats)
    
    return pd.DataFrame(features)

df = pd.read_csv("data/raw/trawlers.csv")

print(f"Total rows before filtering: {len(df)}")
print(f"Unique MMSI before filtering: {df['mmsi'].nunique()}")

df = df[df['speed'].between(0, 30)]
print(f"Rows after speed filter: {len(df)}")
print(f"Unique MMSI after filter: {df['mmsi'].nunique()}")

# load a random 10% that preserves label distribution
df_sampled = df.sample(frac=0.1, random_state=42)

# treat only >=0.5 as fishing (stricter)
df['is_fishing_binary'] = (df['is_fishing'] >= 0.5).astype(int)

# fishing vessels rarely exceed 30 knots
df = df[df['speed'].between(0, 30)]   

print(f"Total rows before filtering: {len(df)}")
print(f"Unique MMSI before filtering: {df['mmsi'].nunique()}")
df = df[df['speed'].between(0, 30)]
print(f"Rows after speed filter: {len(df)}")
print(f"Unique MMSI after filter: {df['mmsi'].nunique()}")

vessel_df = aggregate_vessel_features(df) 
print(vessel_df['is_fishing'].value_counts())

print(f"Total rows before filtering: {len(df)}")
print(f"Unique MMSI before filtering: {df['mmsi'].nunique()}")
df = df[df['speed'].between(0, 30)]
print(f"Rows after speed filter: {len(df)}")
print(f"Unique MMSI after filter: {df['mmsi'].nunique()}")