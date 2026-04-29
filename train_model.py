import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns

vessel_df = pd.read_csv("data/processed/vessel_features.csv")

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
        feats['is_fishing'] = int((group['is_fishing'] >= 0.5).any())
        features.append(feats)
    return pd.DataFrame(features)

files = ["trawlers.csv", "purse_seines.csv", "fixed_gear.csv", 
         "pole_and_line.csv", "trollers.csv", "drifting_longlines.csv"]
dfs = []
for f in files:
    temp = pd.read_csv(f"data/raw/{f}")
    temp = temp[temp['speed'].between(0, 30)]
    dfs.append(temp)
df_combined = pd.concat(dfs, ignore_index=True)
vessel_df = aggregate_vessel_features(df_combined)

print(vessel_df['is_fishing'].value_counts())

# Prepare features and labels
X = vessel_df.drop(['mmsi', 'is_fishing'], axis=1)
y = vessel_df['is_fishing']

# Split (stratify to keep class proportion)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
print(f"Train class distribution:\n{y_train.value_counts()}")
print(f"Test class distribution:\n{y_test.value_counts()}")

# Train Random Forest with class weight balanced
rf = RandomForestClassifier(class_weight='balanced', random_state=42, n_estimators=100)
rf.fit(X_train, y_train)

# Predict
y_pred = rf.predict(X_test)
y_proba = rf.predict_proba(X_test)[:, 1]

# Evaluation
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Non-fishing', 'Fishing']))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Non-fishing', 'Fishing'],
            yticklabels=['Non-fishing', 'Fishing'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

# ROC-AUC
roc_auc = roc_auc_score(y_test, y_proba)
print(f"ROC-AUC Score: {roc_auc:.3f}")

# Feature importances
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nFeature Importances:")
print(importances)

# Optional: tune threshold for better recall (if you want to catch more positives)
from sklearn.metrics import precision_recall_curve
precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba)
f1_scores = 2 * (precisions * recalls) / (precisions + recalls)
best_threshold = thresholds[f1_scores[:-1].argmax()]
print(f"\nOptimal threshold for best F1: {best_threshold:.3f}")

# Re-predict with optimal threshold
y_pred_opt = (y_proba >= best_threshold).astype(int)
print("\nClassification Report with optimal threshold:")
print(classification_report(y_test, y_pred_opt, target_names=['Non-fishing', 'Fishing']))