"""
Export V3 Dispute Prediction Model — XGBoost JSON + ONNX
=========================================================
Re-trains the tuned V3 XGBoost model and exports:
  1. model_v3.json          — native XGBoost JSON format
  2. model_v3.onnx          — ONNX format for onnxruntime-node on Vercel
  3. model_v3_metadata.json — feature names, label encoder mappings,
                              threshold, and preprocessing instructions

The metadata file is critical: it tells the Vercel function how to
encode raw input values (strings → integers) before feeding the model.
"""

import warnings
warnings.filterwarnings("ignore")

import json
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

# ──────────────────────────────────────────────
# 1. LOAD & PREPROCESS (identical to train_model_support_v3.py)
# ──────────────────────────────────────────────
DATA_PATH = "users_with_disputes_support_only_v3.csv"
TARGET = "disputeOpened"

print("=" * 70)
print("EXPORT V3 MODEL — XGBoost JSON + ONNX")
print("=" * 70)

df = pd.read_csv(DATA_PATH)
df.replace("", np.nan, inplace=True)
df = df.dropna(subset=[TARGET])

X = df.drop(columns=[TARGET])
y = df[TARGET].astype(int)

# Numeric columns
numeric_cols = [
    "ampTimeOnSiteMins",
    "ampTotalEvents",
    "ampTotalSessions",
    "ampUserActionEvents",
    "isAuthorized",
    "isRefundEmailSent",
    "lastFullPaidCycleAttempt",
    "localHourOfFirstFullPayment",
    "localHourOfTrialPayment",
    "numberOfFullPaidCharges",
    "selectedTrialPrice",
    "feedback_rating",
    "supportAverageHoursBetweenMessageDays",
    "supportAverageMessageSeverity",
    "supportAverageMinutesBetweenMessages",
    "supportHoursToMessageAfterLastPayment",
    "supportLastMessageSeverity",
    "supportMedianMessageSeverity",
    "supportNumberOfMessages",
    "supportNumberOfRefundMessages",
]
numeric_cols = [c for c in numeric_cols if c in X.columns]

# Drop high-cardinality
high_card_cols = ["cardIssuingBank", "ampRegion", "cardExpiry"]
high_card_cols = [c for c in high_card_cols if c in X.columns]
X = X.drop(columns=high_card_cols)

# Categorical columns
cat_cols = [c for c in X.columns if c not in numeric_cols]

# Convert numeric
for col in numeric_cols:
    X[col] = pd.to_numeric(X[col], errors="coerce")
    X[col] = X[col].fillna(-1)

# Label-encode categorical
label_encoders = {}
for col in cat_cols:
    X[col] = X[col].fillna("MISSING")
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    label_encoders[col] = le

feature_names = list(X.columns)
print(f"Features ({len(feature_names)}): {feature_names}")

# ──────────────────────────────────────────────
# 2. TRAIN / TEST SPLIT  (same seed as training)
# ──────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scale_pos = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

# ──────────────────────────────────────────────
# 3. TRAIN THE TUNED MODEL  (best params from V3 search)
# ──────────────────────────────────────────────
best_params = {
    "subsample": 0.8,
    "reg_lambda": 2,
    "reg_alpha": 0.01,
    "n_estimators": 1000,
    "min_child_weight": 7,
    "max_depth": 3,
    "learning_rate": 0.01,
    "gamma": 0.5,
    "colsample_bytree": 0.7,
}

print("\nTraining tuned XGBoost with best params...")
model = XGBClassifier(
    **best_params,
    scale_pos_weight=scale_pos,
    random_state=42,
    eval_metric="logloss",
    verbosity=0,
)
model.fit(X_train, y_train)

# Quick sanity check
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
y_proba = model.predict_proba(X_test)[:, 1]
y_pred = model.predict(X_test)
print(f"Sanity check — ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}  "
      f"PR-AUC: {average_precision_score(y_test, y_proba):.4f}  "
      f"F1: {f1_score(y_test, y_pred):.4f}")

# ──────────────────────────────────────────────
# 4. EXPORT XGBoost native JSON
# ──────────────────────────────────────────────
model.save_model("model_v3.json")
print("\nSaved: model_v3.json")

# ──────────────────────────────────────────────
# 5. EXPORT to ONNX
# ──────────────────────────────────────────────
from onnxmltools import convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType
import copy

# The onnxmltools converter requires feature names in 'f%d' format.
# We create a temporary copy of the booster with renamed features.
onnx_feature_names = [f"f{i}" for i in range(len(feature_names))]

# Clone the model and rename features for ONNX export
model_for_onnx = copy.deepcopy(model)
model_for_onnx.get_booster().feature_names = onnx_feature_names

# Define input shape: [batch, 36 features]
initial_type = [("features", FloatTensorType([None, len(feature_names)]))]

onnx_model = convert_xgboost(
    model_for_onnx,
    initial_types=initial_type,
    target_opset=15,
    name="dispute_prediction_v3",
)

# Save ONNX
with open("model_v3.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())
print("Saved: model_v3.onnx")

# ──────────────────────────────────────────────
# 6. VERIFY ONNX output matches XGBoost
# ──────────────────────────────────────────────
import onnxruntime as ort

sess = ort.InferenceSession("model_v3.onnx")
input_name = sess.get_inputs()[0].name
output_names = [o.name for o in sess.get_outputs()]

print(f"\nONNX input:   name={input_name}, shape={sess.get_inputs()[0].shape}")
for o in sess.get_outputs():
    print(f"ONNX output:  name={o.name}, shape={o.shape}")

# Run a few test samples through both
test_input = X_test.iloc[:5].values.astype(np.float32)
onnx_results = sess.run(output_names, {input_name: test_input})

# onnx_results[0] = labels, onnx_results[1] = probabilities
onnx_probas = onnx_results[1]  # list of dicts or array
xgb_probas = model.predict_proba(X_test.iloc[:5])

print("\nVerification (first 5 samples):")
print(f"  XGBoost probas (class 1): {xgb_probas[:, 1].tolist()}")

# Parse ONNX probabilities
if isinstance(onnx_probas, list):
    onnx_p1 = [p[1] for p in onnx_probas]
elif isinstance(onnx_probas, np.ndarray):
    if onnx_probas.ndim == 2:
        onnx_p1 = onnx_probas[:, 1].tolist()
    else:
        onnx_p1 = onnx_probas.tolist()
else:
    onnx_p1 = str(onnx_probas)
print(f"  ONNX   probas (class 1): {onnx_p1}")

# ──────────────────────────────────────────────
# 7. BUILD & SAVE METADATA
# ──────────────────────────────────────────────
# Build label encoder mappings: { category_name: { "value_string": encoded_int, ... } }
le_mappings = {}
for col, le in label_encoders.items():
    mapping = {}
    for cls_val, encoded_val in zip(le.classes_, le.transform(le.classes_)):
        mapping[str(cls_val)] = int(encoded_val)
    le_mappings[col] = mapping

metadata = {
    "model_name": "dispute_prediction_v3",
    "model_type": "XGBoost",
    "model_files": {
        "onnx": "model_v3.onnx",
        "xgboost_json": "model_v3.json",
    },
    "optimal_threshold": 0.7279,
    "default_threshold": 0.5,
    "metrics": {
        "roc_auc": 0.8375,
        "pr_auc": 0.3906,
        "f1_default_threshold": 0.3610,
        "f1_optimal_threshold": 0.4280,
    },
    "feature_count": len(feature_names),
    "feature_names_ordered": feature_names,
    "numeric_features": numeric_cols,
    "categorical_features": cat_cols,
    "numeric_missing_sentinel": -1,
    "categorical_missing_sentinel": "MISSING",
    "label_encoders": le_mappings,
    "preprocessing_instructions": {
        "step_1": "For each numeric feature, convert to float. If missing/null/empty, use -1.",
        "step_2": "For each categorical feature, look up the string value in label_encoders[feature_name]. "
                  "If the value is not found, use the encoded value for 'MISSING'.",
        "step_3": "Assemble all 36 feature values as a Float32Array in the exact order of feature_names_ordered.",
        "step_4": "Run ONNX inference. Output[1] contains class probabilities. "
                  "Index [1] is the dispute probability.",
        "step_5": "Compare dispute probability against optimal_threshold (0.7279). "
                  "If >= threshold → predict dispute. Otherwise → no dispute.",
    },
    "onnx_runtime": {
        "input_name": input_name,
        "output_names": output_names,
        "input_shape": [1, len(feature_names)],
        "input_dtype": "float32",
    },
}

with open("model_v3_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)
print("Saved: model_v3_metadata.json")

# ──────────────────────────────────────────────
# 8. FILE SIZE REPORT
# ──────────────────────────────────────────────
import os
for fname in ["model_v3.json", "model_v3.onnx", "model_v3_metadata.json"]:
    size_kb = os.path.getsize(fname) / 1024
    print(f"  {fname}: {size_kb:.1f} KB")

print("\n" + "=" * 70)
print("EXPORT COMPLETE")
print("=" * 70)
