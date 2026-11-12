"""
ANT Fleet Risk - Q5 Step 2: Predict abnormal telematics events
Question: Can speed, location, truck age and driver attributes flag which
          readings turn abnormal, for drivers the model has never seen?
Method  : Logistic Regression vs Random Forest, class-weighted for the 1.1%
          imbalance. GroupKFold by driver: each driver has 320 readings with
          identical driver/truck attributes, so a random split would leak
          driver identity into the test set.
Notes   : event_ind is excluded (it equals the label: leakage).
          Truck make is excluded (1-2 trucks per make = a proxy for driver).
Input   : q5_model_data.csv, riskfactor.tsv
Output  : metrics, q5_roc_pr.png, q5_lr_coefficients.png, q5_driver_scores.csv
"""
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve,
                             precision_recall_curve, classification_report)

df = pd.read_csv("q5_model_data.csv")
y, groups = df["abnormal"], df["driverid"]

num_cols = ["velocity", "idling_ind", "truck_age", "driver_tenure_yrs"]
cat_cols = ["state", "wage_plan"]
X = df[num_cols + cat_cols]

prep = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])
models = {
    "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                            class_weight="balanced_subsample",
                                            random_state=42, n_jobs=-1),
}

# Why not accuracy: predicting "normal" for everything already scores ~98.9%
print(f"All-normal baseline accuracy: {1 - y.mean():.1%} (useless, so we use AUC)")

cv = GroupKFold(n_splits=5)
oof = {}  # out-of-fold probabilities: each row scored by a model that never saw its driver
for name, clf in models.items():
    pipe = Pipeline([("prep", prep), ("clf", clf)])
    p = cross_val_predict(pipe, X, y, cv=cv, groups=groups, method="predict_proba")[:, 1]
    oof[name] = p
    print(f"\n=== {name} (5-fold, grouped by driver) ===")
    print(f"ROC-AUC: {roc_auc_score(y, p):.3f}  (0.5 = random guessing)")
    print(f"PR-AUC : {average_precision_score(y, p):.3f}  (random baseline = {y.mean():.3f})")
    print(classification_report(y, (p >= 0.5).astype(int),
                                target_names=["normal", "abnormal"], digits=3))

# Chart for slide 7: ROC and Precision-Recall curves for both models
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for name, p in oof.items():
    fpr, tpr, _ = roc_curve(y, p)
    prec, rec, _ = precision_recall_curve(y, p)
    ax[0].plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, p):.2f})")
    ax[1].plot(rec, prec, label=f"{name} (AP {average_precision_score(y, p):.2f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=1)
ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
ax[1].axhline(y.mean(), color="k", ls="--", lw=1)
ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curve")
for a in ax:
    a.legend(loc="best", fontsize=8)
plt.tight_layout()
plt.savefig("q5_roc_pr.png", dpi=150)

# Interpretability: Logistic Regression coefficients (standardized, so comparable)
lr = Pipeline([("prep", prep), ("clf", models["Logistic Regression"])]).fit(X, y)
coef = pd.Series(lr.named_steps["clf"].coef_[0],
                 index=lr.named_steps["prep"].get_feature_names_out()).sort_values()
print("\nLogistic Regression coefficients (+ raises abnormal odds):")
print(coef.round(3))
coef.plot.barh(figsize=(8, 5), title="What pushes a reading toward 'abnormal'")
plt.tight_layout()
plt.savefig("q5_lr_coefficients.png", dpi=150)

# Link back to the PIG risk factor: does the model's driver ranking match it?
best = max(oof, key=lambda k: average_precision_score(y, oof[k]))
rf = pd.read_csv("riskfactor.tsv", sep="\t")
drv = (df.assign(pred=oof[best]).groupby("driverid")["pred"].mean()
         .rename("predicted_risk").reset_index().merge(rf, on="driverid"))
drv["actual_alert"] = drv["riskfactor"] >= 7
rho = drv["predicted_risk"].corr(drv["riskfactor"], method="spearman")
hits = drv.nlargest(7, "predicted_risk")["actual_alert"].sum()
print(f"\nBest model by PR-AUC: {best}")
print(f"Spearman correlation, predicted vs actual risk factor: {rho:.2f}")
print(f"Model's top 7 drivers that are real alert drivers: {hits} of 7")
drv.sort_values("predicted_risk", ascending=False).to_csv("q5_driver_scores.csv", index=False)
print("\nSaved q5_roc_pr.png, q5_lr_coefficients.png, q5_driver_scores.csv")