import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib

# loading a raw AIS data and compute the vessel features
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

# load the newly created illegal labels (11 positives)
labels = pd.read_csv("data/processed/vessel_illegal_labels.csv")
merged = vessel_features.merge(labels, on='mmsi', how='left')
merged['is_illegal'] = merged['is_illegal'].fillna(False).astype(int)

print("Label distribution after merge:")
print(merged['is_illegal'].value_counts())


X = merged.drop(['mmsi', 'is_illegal'], axis=1)
y = merged['is_illegal']

# Stratified split (now works because each class has at least 2 samples)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain size: {len(X_train)} (positive: {y_train.sum()})")
print(f"Test size:  {len(X_test)} (positive: {y_test.sum()})")

# Compute scale_pos_weight = (number of negatives) / (number of positives) in training set
neg = (y_train == 0).sum()
pos = (y_train == 1).sum()
scale = neg / pos if pos > 0 else 1
print(f"\nscale_pos_weight = {scale:.2f}")

model = XGBClassifier(
    scale_pos_weight=scale,
    n_estimators=100,          # fewer trees to avoid overfitting
    max_depth=4,
    learning_rate=0.1,
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss',
    subsample=0.8,
    colsample_bytree=0.8
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Legal', 'Illegal']))
print(f"ROC‑AUC: {roc_auc_score(y_test, y_proba):.3f}")

feat_imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nFeature Importances:")
print(feat_imp)

joblib.dump(model, "models/illegal_supervised_model.pkl")
print("\nModel saved to models/illegal_supervised_model.pkl")