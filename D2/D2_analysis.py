"""
CDS 2413 - Project Deliverable 2: Machine Learning Model
Dataset: ai_student_impact_dataset.csv (same dataset as D1)

Run:  python D2_analysis.py                (expects the CSV in the same folder)
      python D2_analysis.py path/to/file.csv

Outputs: D2_results.txt (all numbers for the report) + PNG figures.
"""
import sys
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import (LinearRegression, Ridge, Lasso, ElasticNet,
                                  LogisticRegression)
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor,
                              RandomForestClassifier, GradientBoostingClassifier)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (mean_squared_error, r2_score, accuracy_score,
                             precision_score, recall_score, f1_score,
                             classification_report, confusion_matrix,
                             silhouette_score)
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import linkage, dendrogram

warnings.filterwarnings("ignore")

DATA_FILE = sys.argv[1] if len(sys.argv) > 1 else "ai_student_impact_dataset.csv"
RANDOM_STATE = 2413                      # same seed as D1
TARGET = "Post_Semester_GPA"             # same dependent variable as D1
OTHER_OUTCOMES = ["Skill_Retention_Score", "Burnout_Risk_Level"]  # measured after the semester -> not used as predictors
ID_COLS = ["Student_ID"]

ORDINAL_MAPS = {
    "Burnout_Risk_Level": {"Low": 0, "Medium": 1, "High": 2},
    "Year_of_Study": {"Freshman": 1, "Sophomore": 2, "Junior": 3, "Senior": 4,
                      "Graduate": 5, "1st Year": 1, "2nd Year": 2, "3rd Year": 3, "4th Year": 4},
    "Prompt_Engineering_Skill": {"Beginner": 0, "Intermediate": 1, "Advanced": 2, "Expert": 3,
                                 "Low": 0, "Medium": 1, "High": 2},
    "Anxiety_Level_During_Exams": {"Low": 0, "Medium": 1, "High": 2},
}

out_lines = []
R = {}   # key results, saved to D2_results.json for the report


def log(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    out_lines.append(text)


def section(title):
    log("\n" + "=" * 70)
    log(title)
    log("=" * 70)


# ----------------------------------------------------------------------
# 1. DATA COLLECTION
# ----------------------------------------------------------------------
section("1. DATA COLLECTION")
data = pd.read_csv(DATA_FILE)
log("Shape:", data.shape)
log("Columns and types:")
log(data.dtypes.to_string())
log("\nFirst 5 rows:")
log(data.head().to_string())

# ----------------------------------------------------------------------
# 2. DATA CLEANING
# ----------------------------------------------------------------------
section("2. DATA CLEANING")
data = data.drop(columns=[c for c in ID_COLS if c in data.columns])
log("Missing values per column:")
log(data.isna().sum().to_string())
dups = int(data.duplicated().sum())
log("Duplicate rows:", dups)
data = data.drop_duplicates()
R["rows_start"] = int(len(data) + dups); R["duplicates"] = dups
R["missing"] = int(data.isna().sum().sum())

num_cols = data.select_dtypes(include=np.number).columns.tolist()
cat_cols = [c for c in data.columns if c not in num_cols]
for c in num_cols:
    data[c] = data[c].fillna(data[c].mean())          # numeric -> mean
for c in cat_cols:
    data[c] = data[c].fillna(data[c].mode()[0])       # categorical -> mode

# Outliers (IQR rule) on the numeric predictors
predictor_nums = [c for c in num_cols if c != TARGET and c not in OTHER_OUTCOMES]
mask = pd.Series(False, index=data.index)
log("\nIQR outliers per numeric predictor:")
for c in predictor_nums:
    q1, q3 = data[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    m = (data[c] < q1 - 1.5 * iqr) | (data[c] > q3 + 1.5 * iqr)
    log(f"  {c}: {int(m.sum())}")
    mask |= m
log("Rows flagged as outliers (any column):", int(mask.sum()))
data = data[~mask].reset_index(drop=True)
log("Shape after cleaning:", data.shape)
R["outliers_removed"] = int(mask.sum()); R["rows_clean"] = int(len(data))

# ----------------------------------------------------------------------
# 3. CATEGORICAL VARIABLES
# ----------------------------------------------------------------------
section("3. CATEGORICAL VARIABLES")
encoded = data.copy()
for c in cat_cols:
    vals = sorted(encoded[c].astype(str).unique())
    if set(vals) <= {"True", "False", "true", "false", "Yes", "No", "0", "1"}:
        kind = "binary"
        encoded[c] = encoded[c].astype(str).str.lower().isin(["true", "yes", "1"]).astype(int)
    elif c in ORDINAL_MAPS and set(vals) <= set(ORDINAL_MAPS[c]):
        kind = "ordinal"
        encoded[c] = encoded[c].map(ORDINAL_MAPS[c])
    else:
        kind = "nominal"
    log(f"  {c}: {kind}  -> values {vals}")
    R.setdefault("categorical", []).append([c, kind, vals])
nominal = [c for c in cat_cols if not pd.api.types.is_numeric_dtype(encoded[c])]
encoded = pd.get_dummies(encoded, columns=nominal, drop_first=True, dtype=int)
log("Binary -> 0/1, ordinal -> ordered integers (label encoding), nominal -> one-hot (drop_first).")
log("Encoded shape:", encoded.shape)

# ----------------------------------------------------------------------
# 4. SPLIT  +  5. FEATURE SCALING
# ----------------------------------------------------------------------
section("4. SPLITTING THE DATASET")
X = encoded.drop(columns=[TARGET] + [c for c in OTHER_OUTCOMES if c in encoded.columns])
y = encoded[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE)
log("Independent variables (X):", list(X.columns))
log("Dependent variable (y):", TARGET)
log("Train:", X_train.shape, " Test:", X_test.shape, " (80/20)")
R["n_train"] = int(len(X_train)); R["n_test"] = int(len(X_test)); R["features"] = list(X.columns)

section("5. FEATURE SCALING")
log("StandardScaler (z = (x - mean) / sd), fitted on the training set only, "
    "used for Ridge, Lasso, Elastic Net, Logistic Regression, KNN, SVM and K-means.")
log("Plain Linear/Polynomial regression is fitted on unscaled data so the equation stays in real units.")

# ----------------------------------------------------------------------
# REGRESSION
# ----------------------------------------------------------------------
section("6. REGRESSION MODELS")
reg_models = {
    "Multiple Linear Regression": LinearRegression(),
    "Polynomial Regression (deg 2)": make_pipeline(PolynomialFeatures(2, include_bias=False), LinearRegression()),
    "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "Lasso Regression": make_pipeline(StandardScaler(), Lasso(alpha=0.01)),
    "Elastic Net Regression": make_pipeline(StandardScaler(), ElasticNet(alpha=0.01, l1_ratio=0.5)),
    # extra models (bonus)
    "Random Forest Regressor": RandomForestRegressor(n_estimators=100, max_depth=12, n_jobs=-1, random_state=RANDOM_STATE),
    "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=RANDOM_STATE),
}
rows, reg_preds = [], {}
for name, model in reg_models.items():
    model.fit(X_train, y_train)
    p = model.predict(X_test)
    reg_preds[name] = p
    rows.append({"Model": name, "MSE": mean_squared_error(y_test, p), "R2": r2_score(y_test, p)})
reg_table = pd.DataFrame(rows).sort_values("R2", ascending=False).reset_index(drop=True)
log(reg_table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
best_reg = reg_table.loc[0, "Model"]
log("\nBest-fit model (highest R2):", best_reg)
R["reg_table"] = reg_table.to_dict("records"); R["best_reg"] = best_reg

plt.figure(figsize=(6.5, 5))
plt.scatter(y_test, reg_preds[best_reg], s=6, alpha=0.3)
lo, hi = y_test.min(), y_test.max()
plt.plot([lo, hi], [lo, hi], "r--", label="Perfect prediction")
plt.xlabel("Observed Post_Semester_GPA"); plt.ylabel("Predicted Post_Semester_GPA")
plt.title(f"Observed vs Predicted ({best_reg})"); plt.legend(); plt.tight_layout()
plt.savefig("d2_reg_observed_vs_predicted.png", dpi=180); plt.close()

# Equation: needs a model with an equation. Use the best linear-family model.
section("7. REGRESSION EQUATION")
linear_family = ["Multiple Linear Regression", "Polynomial Regression (deg 2)",
                 "Ridge Regression", "Lasso Regression", "Elastic Net Regression"]
eq_name = next(m for m in reg_table["Model"] if m in linear_family)
if eq_name != best_reg:
    log(f"Note: {best_reg} is a tree ensemble with no single equation; "
        f"equation below is from the best equation-based model: {eq_name}")

if eq_name == "Polynomial Regression (deg 2)":
    pipe = reg_models[eq_name]
    names = pipe[0].get_feature_names_out(X.columns)
    coefs, intercept = pipe[-1].coef_, pipe[-1].intercept_
    eq_model_unscaled = True
elif eq_name == "Multiple Linear Regression":
    names, coefs, intercept = X.columns, reg_models[eq_name].coef_, reg_models[eq_name].intercept_
    eq_model_unscaled = True
else:
    # convert scaled coefficients back to original units: b_j = w_j / sd_j ; b0 = w0 - sum(w_j*mean_j/sd_j)
    sc, lm = reg_models[eq_name][0], reg_models[eq_name][-1]
    names = X.columns
    coefs = lm.coef_ / sc.scale_
    intercept = lm.intercept_ - np.sum(lm.coef_ * sc.mean_ / sc.scale_)
    eq_model_unscaled = False

terms = [f"({c:+.6f} x {n})" for c, n in zip(coefs, names) if abs(c) > 1e-10]
log(f"{TARGET} = {intercept:.6f}")
for t in terms:
    log("      " + t)
coef_table = pd.DataFrame({"Feature": names, "Coefficient": coefs})
coef_table = coef_table[coef_table.Coefficient.abs() > 1e-10]
log("\nCoefficient table:")
log(coef_table.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
log(f"Intercept: {intercept:.6f}")

# 5 random records for the pen-and-paper section
section("8. FIVE RANDOM RECORDS FOR HAND CALCULATION")
hand_name = eq_name
if eq_name == "Polynomial Regression (deg 2)":
    # a degree-2 equation has ~170 terms -> not practical by hand; use the linear equation
    hand_name = "Multiple Linear Regression"
    lr = reg_models[hand_name]
    log(f"Polynomial equation has {len(terms)} terms, so the hand calculation uses the "
        f"Multiple Linear Regression equation (R2 = {reg_table.set_index('Model').R2[hand_name]:.4f}):")
    log(f"{TARGET} = {lr.intercept_:.6f}")
    for c_, n_ in zip(lr.coef_, X.columns):
        log(f"      ({c_:+.6f} x {n_})")
sample_idx = X_test.sample(5, random_state=RANDOM_STATE).index
samp = X_test.loc[sample_idx]
pred5 = reg_models[hand_name].predict(samp)
hm = reg_models[hand_name]
if hand_name == "Multiple Linear Regression":
    R["hand_intercept"] = float(hm.intercept_); R["hand_coefs"] = [float(v) for v in hm.coef_]
else:
    R["hand_intercept"] = float(intercept); R["hand_coefs"] = [float(v) for v in coefs]
R["hand_model"] = hand_name
R["five"] = {"index": [int(i) for i in sample_idx], "X": samp.round(4).values.tolist(),
             "observed": [float(v) for v in y_test.loc[sample_idx]], "predicted": [float(v) for v in pred5]}
log("\nThe 5 records (encoded values to substitute):")
log(samp.T.to_string())
log("\nObserved vs predicted (use these to check your hand calculations):")
log(pd.DataFrame({"Observed": y_test.loc[sample_idx].values, "Predicted": pred5},
                 index=sample_idx).to_string(float_format=lambda v: f"{v:.3f}"))

# ----------------------------------------------------------------------
# CLASSIFICATION
# ----------------------------------------------------------------------
section("9. CLASSIFICATION TARGET")


def gpa_band(g):
    if g >= 3.5:
        return "High"
    if g >= 3.0:
        return "Medium"
    return "Low"


y_cls = y.apply(gpa_band)
log("GPA_Category: High (GPA >= 3.5), Medium (3.0 <= GPA < 3.5), Low (GPA < 3.0)")
log("Counts in cleaned dataset:")
log(y_cls.value_counts().to_string())
R["class_counts_all"] = {k: int(v) for k, v in y_cls.value_counts().items()}

Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    X, y_cls, test_size=0.2, random_state=RANDOM_STATE, stratify=y_cls)

section("10. CLASSIFICATION MODELS")
svm_n = min(10000, len(Xc_train))   # SVM is O(n^2); train on a 10k subsample for speed
cls_models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "K-Nearest Neighbors": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
    "Support Vector Machine": make_pipeline(StandardScaler(), SVC(kernel="rbf")),
    "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=14, n_jobs=-1, random_state=RANDOM_STATE),
    # extra models (bonus)
    "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    "Naive Bayes": GaussianNB(),
}
rows, cls_preds = [], {}
for name, model in cls_models.items():
    if name == "Support Vector Machine":
        sub = Xc_train.sample(svm_n, random_state=RANDOM_STATE).index
        model.fit(Xc_train.loc[sub], yc_train.loc[sub])
    else:
        model.fit(Xc_train, yc_train)
    p = model.predict(Xc_test)
    cls_preds[name] = p
    rows.append({"Model": name,
                 "Accuracy": accuracy_score(yc_test, p),
                 "Precision": precision_score(yc_test, p, average="weighted", zero_division=0),
                 "Recall": recall_score(yc_test, p, average="weighted", zero_division=0),
                 "F1-score": f1_score(yc_test, p, average="weighted", zero_division=0)})
    log(f"\n--- {name} ---")
    log(classification_report(yc_test, p, zero_division=0))
cls_table = pd.DataFrame(rows).sort_values(["F1-score", "Accuracy"], ascending=False).reset_index(drop=True)
log("\nComparison (weighted averages):")
log(cls_table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
best_cls = cls_table.loc[0, "Model"]
log("\nBest classifier (highest F1, then accuracy):", best_cls)
R["cls_table"] = cls_table.to_dict("records"); R["best_cls"] = best_cls

labels = ["Low", "Medium", "High"]
cm = confusion_matrix(yc_test, cls_preds[best_cls], labels=labels)
log("Confusion matrix (rows = actual, cols = predicted):", labels)
log(pd.DataFrame(cm, index=labels, columns=labels).to_string())
R["cm"] = cm.tolist()
plt.figure(figsize=(5, 4))
plt.imshow(cm, cmap="Blues")
for i in range(3):
    for j in range(3):
        plt.text(j, i, cm[i, j], ha="center", va="center")
plt.xticks(range(3), labels); plt.yticks(range(3), labels)
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"Confusion matrix - {best_cls}")
plt.tight_layout(); plt.savefig("d2_confusion_matrix.png", dpi=180); plt.close()

section("11. NUMBER OF ELEMENTS IN EACH CATEGORY (best classifier)")
pred_counts = pd.Series(cls_preds[best_cls]).value_counts().reindex(labels, fill_value=0)
act_counts = yc_test.value_counts().reindex(labels, fill_value=0)
log(pd.DataFrame({"Actual (test set)": act_counts, f"Predicted by {best_cls}": pred_counts}).to_string())
R["counts_actual"] = {k: int(v) for k, v in act_counts.items()}; R["counts_pred"] = {k: int(v) for k, v in pred_counts.items()}

# ----------------------------------------------------------------------
# CLUSTER ANALYSIS
# ----------------------------------------------------------------------
section("12. CLUSTER ANALYSIS (K-means)")
cluster_features = [c for c in ["Weekly_GenAI_Hours", "Traditional_Study_Hours",
                                "Perceived_AI_Dependency", "Skill_Retention_Score",
                                "Post_Semester_GPA"] if c in encoded.columns]
log("Features:", cluster_features)
Z = StandardScaler().fit_transform(encoded[cluster_features])
rng = np.random.RandomState(RANDOM_STATE)
sil_idx = rng.choice(len(Z), size=min(5000, len(Z)), replace=False)

inertias, sils, ks = [], [], range(2, 11)
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Z)
    inertias.append(km.inertia_)
    sils.append(silhouette_score(Z[sil_idx], km.labels_[sil_idx]))
log(pd.DataFrame({"k": list(ks), "Inertia (WCSS)": inertias, "Silhouette": sils})
    .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
best_k = list(ks)[int(np.argmax(sils))]
log("Optimal k (highest silhouette, check elbow plot agrees):", best_k)
R["best_k"] = int(best_k); R["k_table"] = [[int(k), float(i), float(s_)] for k, i, s_ in zip(ks, inertias, sils)]
R["cluster_features"] = cluster_features

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(list(ks), inertias, "o-"); ax[0].set_title("Elbow method"); ax[0].set_xlabel("k"); ax[0].set_ylabel("WCSS")
ax[1].plot(list(ks), sils, "o-", color="green"); ax[1].set_title("Silhouette score"); ax[1].set_xlabel("k")
plt.tight_layout(); plt.savefig("d2_elbow_silhouette.png", dpi=180); plt.close()

km = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE).fit(Z)
encoded["Cluster"] = km.labels_
pcs = PCA(2, random_state=RANDOM_STATE).fit_transform(Z)
plot_i = rng.choice(len(Z), size=min(5000, len(Z)), replace=False)
plt.figure(figsize=(7, 5))
sc_ = plt.scatter(pcs[plot_i, 0], pcs[plot_i, 1], c=km.labels_[plot_i], cmap="tab10", s=6, alpha=0.5)
plt.legend(*sc_.legend_elements(), title="Cluster")
plt.xlabel("PC1"); plt.ylabel("PC2"); plt.title(f"K-means clusters (k={best_k}), PCA view")
plt.tight_layout(); plt.savefig("d2_clusters_pca.png", dpi=180); plt.close()

plt.figure(figsize=(7, 5))
sc_ = plt.scatter(encoded.loc[plot_i, cluster_features[0]], encoded.loc[plot_i, TARGET],
                  c=km.labels_[plot_i], cmap="tab10", s=6, alpha=0.5)
plt.legend(*sc_.legend_elements(), title="Cluster")
plt.xlabel(cluster_features[0]); plt.ylabel(TARGET); plt.title("Clusters: GenAI hours vs GPA")
plt.tight_layout(); plt.savefig("d2_clusters_scatter.png", dpi=180); plt.close()

# Hierarchical clustering on a sample (bonus)
h_idx = rng.choice(len(Z), size=min(1000, len(Z)), replace=False)
plt.figure(figsize=(10, 4))
dendrogram(linkage(Z[h_idx], method="ward"), truncate_mode="lastp", p=30)
plt.title("Hierarchical clustering dendrogram (Ward, 1,000-record sample)")
plt.tight_layout(); plt.savefig("d2_dendrogram.png", dpi=180); plt.close()

section("13. CLUSTER PROFILES (for strategy formulation)")
profile = encoded.groupby("Cluster")[cluster_features].mean()
profile["Size"] = encoded["Cluster"].value_counts().sort_index()
log(profile.to_string(float_format=lambda v: f"{v:.2f}"))
overall = encoded[cluster_features].mean()
log("\nOverall means:")
log(overall.to_string(float_format=lambda v: f"{v:.2f}"))
log("\nRelative profile (+ = above average by >0.25 SD, - = below):")
sd = encoded[cluster_features].std()
for k_, r in profile.iterrows():
    tags = []
    for c in cluster_features:
        zc = (r[c] - overall[c]) / sd[c]
        if zc > 0.25:
            tags.append(f"high {c}")
        elif zc < -0.25:
            tags.append(f"low {c}")
    log(f"  Cluster {k_} (n={int(r['Size'])}): " + (", ".join(tags) or "close to average on all features"))
    R.setdefault("clusters", []).append({"id": int(k_), "size": int(r["Size"]), "means": [float(r[c]) for c in cluster_features], "tags": tags})
R["overall_means"] = [float(overall[c]) for c in cluster_features]

with open("D2_results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out_lines))
with open("D2_results.json", "w", encoding="utf-8") as f:
    json.dump(R, f, indent=1)
print("\nSaved: D2_results.txt, D2_results.json and d2_*.png figures")
