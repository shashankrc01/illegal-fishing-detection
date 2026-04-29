import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report
import joblib

def aggregate_vessel_features(df):
    features = []
    for mmsi, group in df.groupby('mmsi'):
        feats = {'mmsi': mmsi}
        feats['mean_speed'] = group['speed'].mean()
        feats['std_speed'] = group['speed'].std()
        feats['max_speed'] = group['speed'].max()
        feats['loitering_ratio'] = (group['speed'] < 2).mean()
        feats['mean_course_change'] = group['course'].diff().abs().mean()
        feats['mean_dist_shore'] = group['distance_from_shore'].mean()
        feats['mean_dist_port'] = group['distance_from_port'].mean()
        features.append(feats)
    return pd.DataFrame(features)

files = ["trawlers.csv", "purse_seines.csv", "fixed_gear.csv", 
         "pole_and_line.csv", "trollers.csv", "drifting_longlines.csv", "unknown.csv"]

dfs = []
for f in files:
    path = f"data/raw/{f}"
    temp = pd.read_csv(path)
    temp = temp[temp['speed'].between(0, 30)]
    dfs.append(temp)

df_all = pd.concat(dfs, ignore_index=True)
vessel_features = aggregate_vessel_features(df_all)

# Load illegal labels
labels = pd.read_csv("data/processed/vessel_illegal_labels.csv")
merged = vessel_features.merge(labels, on='mmsi', how='left')
merged['is_illegal'] = merged['is_illegal'].fillna(False).astype(int)

# Separate features
X = merged.drop(['mmsi', 'is_illegal'], axis=1)
y = merged['is_illegal']

# Identify the single illegal vessel
illegal_idx = y[y == 1].index
legal_idx = y[y == 0].index

print(f"Legal vessels: {len(legal_idx)}")
print(f"Illegal vessels: {len(illegal_idx)}")

X_legal = X.loc[legal_idx]
clf = IsolationForest(contamination='auto', random_state=42)
clf.fit(X_legal)

# IsolationForest returns -1 for anomalies, 1 for inliers
scores = clf.predict(X)
anomaly_flag = (scores == -1).astype(int)

# Evaluate on the illegal vessel
if len(illegal_idx) == 1:
    illegal_pred = anomaly_flag[illegal_idx[0]]
    print(f"\nIllegal vessel predicted as anomaly: {illegal_pred == 1}")
    print(f"Anomaly score for illegal vessel: {clf.decision_function(X.loc[illegal_idx])[0]:.3f}")

print("\nAnomaly detection results (contamination = auto):")
print(pd.crosstab(y, anomaly_flag, rownames=['True'], colnames=['Predicted Anomaly']))

joblib.dump(clf, "models/anomaly_model.pkl")
print("\nModel saved to models/anomaly_model.pkl")