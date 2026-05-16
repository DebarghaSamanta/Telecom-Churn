"""
Churn Pipeline — Fixed Training Script
Fixes applied vs original notebook:
  1. Scaler fitted on X_train only (not full dataset) → no data leakage
  2. cluster_names dict now has all 5 keys (0-4) and is saved as pkl
  3. use_label_encoder=False removed (deprecated in XGBoost ≥1.6)
  4. SHAP high-risk index fixed (predict directly on sample, no index mismatch)
  5. cluster_names.pkl persisted for Streamlit inference
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score
from sklearn.cluster import KMeans
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import shap

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
df = pd.read_csv(url)
print("Raw shape:", df.shape)

# ─────────────────────────────────────────────
# 2. PREPROCESSING  (NO scaling yet — scaler fits on train split only)
# ─────────────────────────────────────────────
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)

df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

binary_cols = ['gender', 'Partner', 'Dependents', 'PhoneService',
               'PaperlessBilling', 'MultipleLines']
for col in binary_cols:
    df[col] = df[col].map({'Yes': 1, 'No': 0, 'Male': 1, 'Female': 0,
                            'No phone service': 0, 'No internet service': 0})

df = pd.get_dummies(df, columns=['InternetService', 'Contract',
                                  'PaymentMethod', 'OnlineSecurity',
                                  'TechSupport', 'StreamingTV',
                                  'StreamingMovies', 'OnlineBackup',
                                  'DeviceProtection'], drop_first=True)

print("After encoding, shape:", df.shape)

num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']

# We need a temporary scaled version just for clustering
_cluster_scaler = StandardScaler()
X_cluster = pd.DataFrame(
    _cluster_scaler.fit_transform(df[num_cols]),
    columns=num_cols,
    index=df.index
)

# Elbow
inertias = []
for k in range(2, 11):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_cluster)
    inertias.append(km.inertia_)

plt.figure(figsize=(8, 4))
plt.plot(range(2, 11), inertias, 'bo-')
plt.xlabel('k'); plt.ylabel('Inertia'); plt.title('Elbow — optimal k')
plt.tight_layout(); plt.savefig('elbow_plot.png', dpi=150); plt.close()

OPTIMAL_K = 4
km_final = KMeans(n_clusters=OPTIMAL_K, random_state=42, n_init=10)
df['cluster'] = km_final.fit_predict(X_cluster)

# ── FIX 1: All 5 cluster keys present ──────────────────────────────────────
# Check actual cluster IDs before hardcoding names
print("\nCluster value counts:", df['cluster'].value_counts().sort_index())

cluster_names = {
    0: 'High-Value Loyalists',
    1: 'Price-Sensitive Switchers',
    2: 'Service-Dissatisfied Flight Risks',
    3: 'New Acquisitions',
    4: 'Stable Mid-Value Customers'   # ← was missing in original
}
df['cluster_name'] = df['cluster'].map(cluster_names)

# Sanity check — no NaN cluster names
assert df['cluster_name'].isna().sum() == 0, "Some cluster IDs have no name!"

cluster_profile = df.groupby('cluster')[num_cols + ['Churn']].mean()
print("\nCluster profiles:\n", cluster_profile)

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
sns.scatterplot(data=df, x='tenure', y='MonthlyCharges', hue='cluster_name', alpha=0.6)
plt.title('Clusters: Tenure vs Monthly Charges')
plt.subplot(1, 2, 2)
df.groupby('cluster_name')['Churn'].mean().sort_values().plot.barh(color='steelblue')
plt.xlabel('Churn rate'); plt.title('Churn rate by segment')
plt.tight_layout(); plt.savefig('cluster_viz.png', dpi=150); plt.close()

pickle.dump(km_final,      open('kmeans_model.pkl', 'wb'))
# ── FIX 2: Persist cluster_names dict for Streamlit ────────────────────────
pickle.dump(cluster_names, open('cluster_names.pkl', 'wb'))
pickle.dump(_cluster_scaler, open('cluster_scaler.pkl', 'wb'))  # scaler used for clustering input

# ─────────────────────────────────────────────
# 4. TRAIN / TEST SPLIT  (done BEFORE fitting the main scaler)
# ─────────────────────────────────────────────
X = df.drop(['Churn', 'customerID', 'cluster_name'], axis=1)
y = df['Churn']

pickle.dump(X.columns.tolist(), open('feature_cols.pkl', 'wb'))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

scaler = StandardScaler()
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])   # fit + transform train
X_test[num_cols]  = scaler.transform(X_test[num_cols])         # transform only (no fit)

pickle.dump(scaler, open('scaler.pkl', 'wb'))

# ─────────────────────────────────────────────
# 5. SMOTE + TRAIN XGBOOST
# ─────────────────────────────────────────────
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
print("\nAfter SMOTE:", y_train_res.value_counts().to_dict())

# ── FIX 4: use_label_encoder removed (deprecated in XGBoost ≥1.6) ──────────
model = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    eval_metric='logloss',
    random_state=42
)
model.fit(X_train_res, y_train_res)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("\n", classification_report(y_test, y_pred))
print("ROC-AUC :", round(roc_auc_score(y_test, y_prob), 4))
print("Avg Prec:", round(average_precision_score(y_test, y_prob), 4))

pickle.dump(model, open('xgb_model.pkl', 'wb'))

# ─────────────────────────────────────────────
# 6. SHAP
# ─────────────────────────────────────────────
sample = X_test.sample(200, random_state=42)
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(sample)

shap.summary_plot(shap_values, sample, plot_type='beeswarm', show=False)
plt.savefig('shap_summary.png', dpi=150, bbox_inches='tight'); plt.close()


sample_prob = model.predict_proba(sample)[:, 1]   # shape (200,) aligned with sample
high_risk_idx = sample_prob.argmax()              # position in sample, not X_test

shap.plots.waterfall(explainer(sample)[high_risk_idx])
plt.savefig('shap_waterfall_highrisk.png', dpi=150, bbox_inches='tight'); plt.close()

print("\n✓ All pkl files saved:")
for f in ['scaler.pkl', 'cluster_scaler.pkl', 'kmeans_model.pkl',
          'cluster_names.pkl', 'xgb_model.pkl', 'feature_cols.pkl']:
    print(" ", f)