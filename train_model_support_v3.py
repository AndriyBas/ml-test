"""
Dispute Prediction Model Training — Support-Only Dataset V3
=============================================================
Trains and evaluates ML models to predict whether a user will open a dispute,
using the V3 enriched dataset that includes support-interaction features.

V3 dataset differences from V2:
  - Removed: ampCountry, formId, locale, original_city, original_postal_code,
             supportAction
  - Total columns: 40 (vs 46 in V2)

Target: disputeOpened (binary classification, imbalanced)

Models compared:
  1. Random Forest (balanced)
  2. HistGradientBoosting (handles NaN natively)
  3. XGBoost (handles NaN natively)

Handles:
  - Class imbalance via class weights / scale_pos_weight
  - Missing values
  - Categorical encoding (label encoding for tree models)
  - High-cardinality feature handling
  - Hyperparameter tuning via RandomizedSearchCV
  - Threshold optimization for F1
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
    f1_score,
    ConfusionMatrixDisplay,
)
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from xgboost import XGBClassifier

# ──────────────────────────────────────────────
# 1. LOAD DATA
# ──────────────────────────────────────────────
DATA_PATH = "users_with_disputes_support_only_v3.csv"
TARGET = "disputeOpened"

print("=" * 70)
print("DISPUTE PREDICTION MODEL TRAINING — SUPPORT-ONLY DATASET V3")
print("=" * 70)

df = pd.read_csv(DATA_PATH)
print(f"\nDataset shape: {df.shape}")
print(f"Columns ({len(df.columns)}):\n  {list(df.columns)}")
print(f"\nTarget distribution:\n{df[TARGET].value_counts()}")
pos_count = df[TARGET].value_counts().get(1, 0)
neg_count = df[TARGET].value_counts().get(0, 0)
if pos_count > 0:
    print(f"Imbalance ratio: {neg_count / pos_count:.1f}:1")
else:
    print("WARNING: No positive samples found!")

# ──────────────────────────────────────────────
# 2. PREPROCESSING
# ──────────────────────────────────────────────
print("\n" + "=" * 70)
print("PREPROCESSING")
print("=" * 70)

# Replace empty strings with NaN
df.replace("", np.nan, inplace=True)

# Drop rows where target is missing
before = len(df)
df = df.dropna(subset=[TARGET])
after = len(df)
if before != after:
    print(f"Dropped {before - after} rows with missing target (kept {after})")

# Separate features and target
X = df.drop(columns=[TARGET])
y = df[TARGET].astype(int)

# ── Define numeric columns ──
# NOTE: V3 has no supportSeverity (removed in V2) and no supportAction (removed in V3)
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
    # Support numeric features (V3 — no supportSeverity)
    "supportAverageHoursBetweenMessageDays",
    "supportAverageMessageSeverity",
    "supportAverageMinutesBetweenMessages",
    "supportHoursToMessageAfterLastPayment",
    "supportLastMessageSeverity",
    "supportMedianMessageSeverity",
    "supportNumberOfMessages",
    "supportNumberOfRefundMessages",
]

# Filter to columns that actually exist
numeric_cols = [c for c in numeric_cols if c in X.columns]
print(f"Numeric features ({len(numeric_cols)}): {numeric_cols}")

# ── Drop high-cardinality columns unlikely to generalize ──
# NOTE: V3 already removed original_city, original_postal_code, ampCountry
#       Still present and high-cardinality: cardIssuingBank, ampRegion, cardExpiry
high_card_cols = [
    "cardIssuingBank",
    "ampRegion",
    "cardExpiry",
]
high_card_cols = [c for c in high_card_cols if c in X.columns]
print(f"Dropping high-cardinality columns: {high_card_cols}")
X = X.drop(columns=high_card_cols)

# ── Identify categorical columns (everything that's not numeric) ──
cat_cols = [c for c in X.columns if c not in numeric_cols]
print(f"Categorical features ({len(cat_cols)}): {cat_cols}")

# ── Convert numeric columns ──
for col in numeric_cols:
    X[col] = pd.to_numeric(X[col], errors="coerce")

# Fill numeric NaN with -1 (safe sentinel for tree models)
for col in numeric_cols:
    X[col] = X[col].fillna(-1)

# ── Label-encode categorical features ──
label_encoders = {}
for col in cat_cols:
    X[col] = X[col].fillna("MISSING")
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    label_encoders[col] = le

# Verify no NaN remaining
nan_count = X.isna().sum().sum()
print(f"\nRemaining NaN values: {nan_count}")
assert nan_count == 0, "Still have NaN values!"

print(f"Final feature matrix shape: {X.shape}")
print(f"Features ({len(X.columns)}): {list(X.columns)}")

# ──────────────────────────────────────────────
# 3. TRAIN / TEST SPLIT
# ──────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain set: {X_train.shape[0]} samples  (dispute={y_train.sum()})")
print(f"Test set:  {X_test.shape[0]} samples  (dispute={y_test.sum()})")

# Compute scale_pos_weight for XGBoost
scale_pos = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
print(f"scale_pos_weight for XGBoost: {scale_pos:.1f}")

# ──────────────────────────────────────────────
# 4. BASELINE MODELS (default params)
# ──────────────────────────────────────────────
print("\n" + "=" * 70)
print("PHASE 1: BASELINE MODEL COMPARISON")
print("=" * 70)

baseline_models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=500, class_weight="balanced_subsample",
        max_depth=15, min_samples_leaf=2,
        random_state=42, n_jobs=-1,
    ),
    "HistGradientBoosting": HistGradientBoostingClassifier(
        max_iter=500, max_depth=6, learning_rate=0.05,
        class_weight="balanced", random_state=42,
    ),
    "XGBoost": XGBClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        scale_pos_weight=scale_pos, subsample=0.8, colsample_bytree=0.8,
        random_state=42, eval_metric="logloss", verbosity=0,
    ),
}

baseline_results = {}
for name, model in baseline_models.items():
    print(f"\n--- {name} ---")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    roc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)
    f1 = f1_score(y_test, y_pred)

    baseline_results[name] = {
        "model": model, "roc_auc": roc, "pr_auc": pr_auc, "f1": f1,
        "y_pred": y_pred, "y_proba": y_proba,
    }
    print(f"ROC-AUC: {roc:.4f}  |  PR-AUC: {pr_auc:.4f}  |  F1: {f1:.4f}")
    print(classification_report(y_test, y_pred, target_names=["No Dispute", "Dispute"]))

# Pick the best baseline model by PR-AUC (more appropriate for imbalanced data)
best_baseline_name = max(baseline_results, key=lambda k: baseline_results[k]["pr_auc"])
print(f"\n>>> Best baseline model: {best_baseline_name} "
      f"(PR-AUC={baseline_results[best_baseline_name]['pr_auc']:.4f})")

# ──────────────────────────────────────────────
# 5. HYPERPARAMETER TUNING (best model)
# ──────────────────────────────────────────────
print("\n" + "=" * 70)
print(f"PHASE 2: HYPERPARAMETER TUNING — {best_baseline_name}")
print("=" * 70)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

if "XGBoost" in best_baseline_name:
    param_dist = {
        "n_estimators": [300, 500, 700, 1000],
        "max_depth": [3, 4, 5, 6, 7, 8],
        "learning_rate": [0.01, 0.03, 0.05, 0.08, 0.1],
        "subsample": [0.6, 0.7, 0.8, 0.9],
        "colsample_bytree": [0.5, 0.6, 0.7, 0.8, 0.9],
        "min_child_weight": [1, 3, 5, 7, 10],
        "gamma": [0, 0.1, 0.3, 0.5, 1.0],
        "reg_alpha": [0, 0.01, 0.1, 1.0],
        "reg_lambda": [1, 1.5, 2, 5],
    }
    base_estimator = XGBClassifier(
        scale_pos_weight=scale_pos, random_state=42,
        eval_metric="logloss", verbosity=0,
    )
elif "Random Forest" in best_baseline_name:
    param_dist = {
        "n_estimators": [300, 500, 700, 1000],
        "max_depth": [5, 8, 10, 15, 20, None],
        "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf": [1, 2, 4, 8],
        "max_features": ["sqrt", "log2", 0.3, 0.5, 0.7],
        "class_weight": ["balanced", "balanced_subsample"],
    }
    base_estimator = RandomForestClassifier(random_state=42, n_jobs=-1)
else:  # HistGradientBoosting
    param_dist = {
        "max_iter": [300, 500, 700, 1000],
        "max_depth": [3, 4, 5, 6, 7, 8],
        "learning_rate": [0.01, 0.03, 0.05, 0.08, 0.1],
        "min_samples_leaf": [5, 10, 20, 30, 50],
        "max_leaf_nodes": [15, 31, 63, 127],
        "l2_regularization": [0, 0.01, 0.1, 1.0, 10.0],
        "max_bins": [128, 255],
        "class_weight": ["balanced"],
    }
    base_estimator = HistGradientBoostingClassifier(random_state=42)

print("Running RandomizedSearchCV (80 iterations, 5-fold CV)...")
search = RandomizedSearchCV(
    base_estimator,
    param_distributions=param_dist,
    n_iter=80,
    scoring="average_precision",   # PR-AUC — best for imbalanced
    cv=cv,
    random_state=42,
    n_jobs=-1,
    verbose=1,
)
search.fit(X_train, y_train)

print(f"\nBest CV PR-AUC: {search.best_score_:.4f}")
print(f"Best parameters:\n{search.best_params_}")

# ──────────────────────────────────────────────
# 6. FINAL EVALUATION ON TEST SET
# ──────────────────────────────────────────────
print("\n" + "=" * 70)
print("PHASE 3: FINAL EVALUATION (Tuned Model on Test Set)")
print("=" * 70)

best_model = search.best_estimator_
y_pred_tuned = best_model.predict(X_test)
y_proba_tuned = best_model.predict_proba(X_test)[:, 1]

roc_tuned = roc_auc_score(y_test, y_proba_tuned)
pr_auc_tuned = average_precision_score(y_test, y_proba_tuned)
f1_tuned = f1_score(y_test, y_pred_tuned)

print(f"ROC-AUC: {roc_tuned:.4f}  |  PR-AUC: {pr_auc_tuned:.4f}  |  F1: {f1_tuned:.4f}")
print(f"\nClassification Report (threshold=0.5):")
print(classification_report(y_test, y_pred_tuned, target_names=["No Dispute", "Dispute"]))

print("Confusion Matrix (threshold=0.5):")
cm = confusion_matrix(y_test, y_pred_tuned)
print(cm)
tn, fp, fn, tp = cm.ravel()
print(f"  True Negatives:  {tn}")
print(f"  False Positives: {fp}")
print(f"  False Negatives: {fn}")
print(f"  True Positives:  {tp}")

# ──────────────────────────────────────────────
# 7. THRESHOLD OPTIMIZATION
# ──────────────────────────────────────────────
print("\n" + "=" * 70)
print("PHASE 4: THRESHOLD OPTIMIZATION")
print("=" * 70)

precision_vals, recall_vals, thresholds_pr = precision_recall_curve(y_test, y_proba_tuned)
f1_scores = 2 * (precision_vals[:-1] * recall_vals[:-1]) / (precision_vals[:-1] + recall_vals[:-1] + 1e-8)
best_threshold_idx = np.argmax(f1_scores)
best_threshold = thresholds_pr[best_threshold_idx]

print(f"Default threshold: 0.5  →  F1={f1_tuned:.4f}")
y_pred_optimized = (y_proba_tuned >= best_threshold).astype(int)
f1_optimized = f1_score(y_test, y_pred_optimized)
print(f"Optimal threshold: {best_threshold:.4f}  →  F1={f1_optimized:.4f}")
print(f"\nClassification Report (optimized threshold={best_threshold:.4f}):")
print(classification_report(y_test, y_pred_optimized, target_names=["No Dispute", "Dispute"]))

cm_opt = confusion_matrix(y_test, y_pred_optimized)
print("Confusion Matrix (optimized threshold):")
print(cm_opt)
tn2, fp2, fn2, tp2 = cm_opt.ravel()
print(f"  True Negatives:  {tn2}")
print(f"  False Positives: {fp2}")
print(f"  False Negatives: {fn2}")
print(f"  True Positives:  {tp2}")

# ──────────────────────────────────────────────
# 8. FEATURE IMPORTANCE
# ──────────────────────────────────────────────
print("\n" + "=" * 70)
print("PHASE 5: FEATURE IMPORTANCE")
print("=" * 70)

if hasattr(best_model, "feature_importances_"):
    importances = best_model.feature_importances_
    feat_imp = pd.Series(importances, index=X.columns).sort_values(ascending=False)
else:
    from sklearn.inspection import permutation_importance
    perm_imp = permutation_importance(
        best_model, X_test, y_test, n_repeats=10,
        random_state=42, scoring="average_precision"
    )
    feat_imp = pd.Series(perm_imp.importances_mean, index=X.columns).sort_values(ascending=False)

print("\nTop 20 features:")
for feat, imp in feat_imp.head(20).items():
    bar = "█" * int(imp / max(feat_imp.max(), 1e-8) * 40)
    print(f"  {feat:<45s} {imp:.4f}  {bar}")

# ──────────────────────────────────────────────
# 9. SUPPORT FEATURE ANALYSIS
# ──────────────────────────────────────────────
print("\n" + "=" * 70)
print("PHASE 6: SUPPORT FEATURE IMPACT ANALYSIS")
print("=" * 70)

support_features = [c for c in X.columns if c.startswith("support")]
non_support_features = [c for c in X.columns if not c.startswith("support")]

print(f"Support features ({len(support_features)}): {support_features}")
print(f"Non-support features ({len(non_support_features)}): {non_support_features}")

support_importance = feat_imp[feat_imp.index.isin(support_features)].sum()
total_importance = feat_imp.sum()
print(f"\nSupport features total importance: {support_importance:.4f} "
      f"({support_importance / total_importance * 100:.1f}% of total)")

# Train a model WITHOUT support features for comparison
print("\nTraining comparison model WITHOUT support features...")
X_train_nosup = X_train[non_support_features]
X_test_nosup = X_test[non_support_features]

if "XGBoost" in best_baseline_name:
    model_nosup = XGBClassifier(
        **search.best_params_, scale_pos_weight=scale_pos,
        random_state=42, eval_metric="logloss", verbosity=0,
    )
elif "Random Forest" in best_baseline_name:
    model_nosup = RandomForestClassifier(**search.best_params_, random_state=42, n_jobs=-1)
else:
    model_nosup = HistGradientBoostingClassifier(**search.best_params_, random_state=42)

model_nosup.fit(X_train_nosup, y_train)
y_proba_nosup = model_nosup.predict_proba(X_test_nosup)[:, 1]
y_pred_nosup = model_nosup.predict(X_test_nosup)

roc_nosup = roc_auc_score(y_test, y_proba_nosup)
pr_auc_nosup = average_precision_score(y_test, y_proba_nosup)
f1_nosup = f1_score(y_test, y_pred_nosup)

print(f"  WITHOUT support features → ROC-AUC: {roc_nosup:.4f}  PR-AUC: {pr_auc_nosup:.4f}  F1: {f1_nosup:.4f}")
print(f"  WITH    support features → ROC-AUC: {roc_tuned:.4f}  PR-AUC: {pr_auc_tuned:.4f}  F1: {f1_tuned:.4f}")
print(f"  Δ ROC-AUC: {roc_tuned - roc_nosup:+.4f}  Δ PR-AUC: {pr_auc_tuned - pr_auc_nosup:+.4f}  Δ F1: {f1_tuned - f1_nosup:+.4f}")

# ──────────────────────────────────────────────
# 10. COMPARISON TABLE
# ──────────────────────────────────────────────
print("\n" + "=" * 70)
print("MODEL COMPARISON TABLE")
print("=" * 70)
print(f"{'Model':<30s} {'ROC-AUC':>10s} {'PR-AUC':>10s} {'F1':>10s}")
print("-" * 60)
for name, res in baseline_results.items():
    marker = " ← best" if name == best_baseline_name else ""
    print(f"{name:<30s} {res['roc_auc']:>10.4f} {res['pr_auc']:>10.4f} {res['f1']:>10.4f}{marker}")
print(f"{'Tuned ' + best_baseline_name:<30s} {roc_tuned:>10.4f} {pr_auc_tuned:>10.4f} {f1_tuned:>10.4f}")
print(f"{'Tuned + Opt. Threshold':<30s} {roc_tuned:>10.4f} {pr_auc_tuned:>10.4f} {f1_optimized:>10.4f}")
print(f"{'Without Support Features':<30s} {roc_nosup:>10.4f} {pr_auc_nosup:>10.4f} {f1_nosup:>10.4f}")

# ──────────────────────────────────────────────
# 11. PLOTS
# ──────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(20, 11))
fig.suptitle(f"Dispute Prediction (Support Dataset V3) — {best_baseline_name} (Tuned)",
             fontsize=14, fontweight="bold")

# 11a. ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_proba_tuned)
fpr_nosup, tpr_nosup, _ = roc_curve(y_test, y_proba_nosup)
axes[0, 0].plot(fpr, tpr, color="darkorange", lw=2, label=f"With support (AUC={roc_tuned:.4f})")
axes[0, 0].plot(fpr_nosup, tpr_nosup, color="gray", lw=2, ls="--", label=f"No support (AUC={roc_nosup:.4f})")
axes[0, 0].plot([0, 1], [0, 1], "k--", lw=1)
axes[0, 0].set_xlabel("False Positive Rate")
axes[0, 0].set_ylabel("True Positive Rate")
axes[0, 0].set_title("ROC Curve")
axes[0, 0].legend(loc="lower right")
axes[0, 0].grid(alpha=0.3)

# 11b. Precision-Recall Curve
pr_nosup_vals_p, pr_nosup_vals_r, _ = precision_recall_curve(y_test, y_proba_nosup)
axes[0, 1].plot(recall_vals, precision_vals, color="steelblue", lw=2,
                label=f"With support (PR-AUC={pr_auc_tuned:.4f})")
axes[0, 1].plot(pr_nosup_vals_r, pr_nosup_vals_p, color="gray", lw=2, ls="--",
                label=f"No support (PR-AUC={pr_auc_nosup:.4f})")
axes[0, 1].axvline(x=recall_vals[best_threshold_idx], color="red", linestyle="--", alpha=0.5,
                    label=f"Best thresh={best_threshold:.4f}")
axes[0, 1].set_xlabel("Recall")
axes[0, 1].set_ylabel("Precision")
axes[0, 1].set_title("Precision-Recall Curve")
axes[0, 1].legend(loc="upper right")
axes[0, 1].grid(alpha=0.3)

# 11c. Baseline model comparison
model_names = list(baseline_results.keys()) + ["Tuned", "No Support"]
pr_aucs = [baseline_results[n]["pr_auc"] for n in baseline_results] + [pr_auc_tuned, pr_auc_nosup]
colors = ["#4e79a7", "#59a14f", "#f28e2b", "#e15759", "#b07aa1"]
bars = axes[0, 2].barh(model_names, pr_aucs, color=colors[:len(model_names)], alpha=0.85)
axes[0, 2].set_xlabel("PR-AUC")
axes[0, 2].set_title("Model Comparison (PR-AUC)")
for bar, val in zip(bars, pr_aucs):
    axes[0, 2].text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                    f"{val:.4f}", va="center", fontsize=9)
axes[0, 2].grid(axis="x", alpha=0.3)

# 11d. Confusion Matrix
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred_optimized,
    display_labels=["No Dispute", "Dispute"],
    cmap="Blues", ax=axes[1, 0],
)
axes[1, 0].set_title(f"Confusion Matrix (threshold={best_threshold:.4f})")

# 11e. Feature Importance (Top 20)
top_n = feat_imp.head(20)
bar_colors = ["#e15759" if feat.startswith("support") else "#4e79a7" for feat in top_n.index[::-1]]
axes[1, 1].barh(top_n.index[::-1], top_n.values[::-1], color=bar_colors, alpha=0.85)
axes[1, 1].set_xlabel("Importance")
axes[1, 1].set_title("Top 20 Feature Importances")
axes[1, 1].grid(axis="x", alpha=0.3)
# Add legend for colors
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor="#e15759", alpha=0.85, label="Support feature"),
                   Patch(facecolor="#4e79a7", alpha=0.85, label="Other feature")]
axes[1, 1].legend(handles=legend_elements, loc="lower right")

# 11f. Support vs Non-Support importance pie
support_imp = feat_imp[feat_imp.index.isin(support_features)].sum()
other_imp = feat_imp[~feat_imp.index.isin(support_features)].sum()
axes[1, 2].pie(
    [support_imp, other_imp],
    labels=["Support Features", "Other Features"],
    autopct="%1.1f%%",
    colors=["#e15759", "#4e79a7"],
    startangle=90,
    textprops={"fontsize": 11},
)
axes[1, 2].set_title("Feature Importance Share")

plt.tight_layout()
plt.savefig("model_evaluation_support_v3.png", dpi=150, bbox_inches="tight")
print("\nPlots saved to model_evaluation_support_v3.png")

# ──────────────────────────────────────────────
# 12. SUMMARY
# ──────────────────────────────────────────────
print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)
print(f"Dataset:                   {DATA_PATH}")
print(f"Samples:                   {len(df)}")
print(f"Features used:             {X.shape[1]}")
print(f"  - Support features:      {len(support_features)}")
print(f"  - Other features:        {len(non_support_features)}")
print(f"Best model:                {best_baseline_name}")
print(f"Best parameters:           {search.best_params_}")
print(f"ROC-AUC (test):            {roc_tuned:.4f}")
print(f"PR-AUC (test):             {pr_auc_tuned:.4f}")
print(f"F1 (default thresh 0.5):   {f1_tuned:.4f}")
print(f"F1 (optimized thresh):     {f1_optimized:.4f}")
print(f"Optimal threshold:         {best_threshold:.4f}")
print(f"\nSupport features impact:")
print(f"  PR-AUC with support:     {pr_auc_tuned:.4f}")
print(f"  PR-AUC without support:  {pr_auc_nosup:.4f}")
print(f"  Δ PR-AUC:                {pr_auc_tuned - pr_auc_nosup:+.4f}")
print("=" * 70)
print("Done!")
