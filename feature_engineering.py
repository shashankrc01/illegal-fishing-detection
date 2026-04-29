import pandas as pd
import numpy as np

def aggregate_vessel_features(df):
    """Convert point‑level AIS data to vessel‑level features."""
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
        
        # Label: 1 if ANY point in group has is_fishing > 0
        feats['is_fishing'] = int((group['is_fishing'] > 0).any())
        
        features.append(feats)
    
    return pd.DataFrame(features)

# Load a sample (adjust nrows or use whole file)
df = pd.read_csv("data/raw/trawlers.csv", nrows=200000)
vessel_df = aggregate_vessel_features(df)
print(vessel_df.head())
print(vessel_df['is_fishing'].value_counts())