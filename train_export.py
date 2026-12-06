"""Reproduce Model_9_FE_FS_v3 pipeline for XGBClassifier and export artifacts for the web app.

Run:  python train_export.py <raw_csv_path>
Outputs go to ./model and ./data next to this script.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
(ROOT / "model").mkdir(exist_ok=True)
(ROOT / "data").mkdir(exist_ok=True)

RAW = sys.argv[1]

# ---------------- Cleaning (v3 cells 6-10) ----------------
df = pd.read_csv(RAW)
raw_rows = len(df)
df["vehicle_age"] = df["vehicle_age"].astype("Int64")
df["age_driving_licence"] = df["age_driving_licence"].astype("Int64")
df = df.dropna(subset=["fuel_type", "vehicle_value", "age_driving_licence", "vehicle_age"]).copy()
print("after cleaning:", df.shape, "(expected 352338 rows)")

target = "policy_type"
candidate_features = [
    "business_type", "driver_age", "vehicle_age", "age_driving_licence", "fuel_type",
    "vehicle_value", "seats", "power_to_weight_ratio", "vehicle_brand",
    "municipality_type", "circulation_area",
]
df = df[["insured_id", "year", target] + candidate_features].copy()

# ---------------- Final feature set of v3 (FS + keep-back + ratio) ----------------
numeric_cols = ["driver_age", "vehicle_age", "age_driving_licence", "vehicle_value", "seats",
                "power_to_weight_ratio", "value_per_seat", "licence_experience_ratio"]
categorical_cols = ["year", "business_type", "fuel_type", "vehicle_brand",
                    "municipality_type", "circulation_area"]
model_features = ["year", "driver_age", "vehicle_age", "age_driving_licence", "vehicle_value", "seats",
                  "power_to_weight_ratio", "business_type", "fuel_type", "vehicle_brand",
                  "municipality_type", "circulation_area", "value_per_seat", "licence_experience_ratio"]


def add_ratio_features(d):
    d = d.copy()
    d["value_per_seat"] = d["vehicle_value"] / d["seats"]
    d["licence_experience_ratio"] = d["age_driving_licence"] / d["driver_age"]
    return d


def build_pipeline():
    encoder = ColumnTransformer(
        sparse_threshold=1.0,
        transformers=[
            ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                      ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True))]),
             categorical_cols),
            ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_cols),
        ],
    )
    model = XGBClassifier(objective="multi:softprob", n_estimators=300, learning_rate=0.05, max_depth=6,
                          subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)
    return Pipeline([("encoder", encoder), ("scaler", StandardScaler(with_mean=False)), ("model", model)])


classes = np.array(["CC", "COMP_E", "COMP_N", "TP", "TPG"])
le = LabelEncoder().fit(classes)


def evaluate(y_true, proba, k=3):
    y_true = np.asarray(y_true)
    order = np.argsort(-proba, axis=1)
    ranks = np.argmax(classes[order] == y_true[:, None], axis=1) + 1
    hit = (ranks <= k).astype(float)
    ndcg = np.where(ranks <= k, 1 / np.log2(ranks + 1), 0.0)
    return {"Hit@3": hit.mean(), "MRR": (1 / ranks).mean(), "NDCG@3": ndcg.mean()}


unique_ids = df["insured_id"].unique()
results = {}
for split, test_size in [("70:30", 0.30), ("80:20", 0.20)]:
    ids_tr, ids_te = train_test_split(unique_ids, test_size=test_size, random_state=42)
    tr = add_ratio_features(df[df["insured_id"].isin(ids_tr)])
    te = add_ratio_features(df[df["insured_id"].isin(ids_te)])
    pipe = build_pipeline()
    pipe.fit(tr[model_features], le.transform(tr[target]))
    proba = pipe.predict_proba(te[model_features])
    m = evaluate(te[target], proba)
    results[split] = dict(pipe=pipe, te=te, proba=proba, metrics=m)
    print(split, {k: round(v, 4) for k, v in m.items()})

# ---------------- Export the 80:20 model (most training data, evaluated on held-out test) ----------------
best = results["80:20"]
pipe, te, proba = best["pipe"], best["te"], best["proba"]
# XGBoost -> JSON (portable across OS/versions); encoder + scaler -> joblib
pipe.named_steps["model"].get_booster().save_model(str(ROOT / "model" / "xgb_model.json"))
joblib.dump({"preprocess": Pipeline(pipe.steps[:-1]), "classes": list(classes), "model_features": model_features,
             "numeric_cols": numeric_cols, "categorical_cols": categorical_cols},
            ROOT / "model" / "preprocess.joblib")

# ---------------- Data for the dashboard ----------------
full = add_ratio_features(df)

# options for input form
options = {c: sorted(full[c].dropna().astype(str).unique().tolist()) for c in categorical_cols if c != "year"}
options["year"] = sorted(full["year"].unique().astype(int).tolist())
ranges = {}
for c in ["driver_age", "vehicle_age", "age_driving_licence", "vehicle_value", "seats", "power_to_weight_ratio"]:
    s = pd.to_numeric(full[c], errors="coerce")
    ranges[c] = {"min": float(s.min()), "max": float(s.max()), "median": float(s.median()),
                 "p01": float(s.quantile(0.01)), "p99": float(s.quantile(0.99))}

# overview
class_dist = full[target].value_counts().reindex(classes).astype(int).to_dict()
class_by_year = full.groupby(["year", target]).size().unstack(fill_value=0).reindex(columns=classes).astype(int)

# per-class metrics of XGBClassifier on 80:20 test (computed here)
y_te = te[target].to_numpy()
per_class = []
for c in classes:
    mask = y_te == c
    per_class.append({"Class": c, "n": int(mask.sum()), **evaluate(y_te[mask], proba[mask])})

# top-1 confusion
pred1 = classes[np.argmax(proba, axis=1)]
confusion = pd.crosstab(pd.Series(y_te, name="actual"), pd.Series(pred1, name="predicted")) \
    .reindex(index=classes, columns=classes, fill_value=0).astype(int)

# feature importance (gain) aggregated back to original features
feat_names = pipe.named_steps["encoder"].get_feature_names_out()
booster = pipe.named_steps["model"].get_booster()
gain = booster.get_score(importance_type="gain")
imp = pd.Series({feat_names[int(k[1:])]: v for k, v in gain.items()})


def base_name(n):
    n = n.split("__", 1)[1]
    for c in sorted(categorical_cols, key=len, reverse=True):
        if n.startswith(c + "_"):
            return c
    return n


imp_orig = imp.groupby(imp.index.map(base_name)).sum()
imp_orig = (imp_orig / imp_orig.sum()).sort_values(ascending=False)

# model comparison (from v3 notebook outputs)
comparison = [
    ["XGBClassifier", 0.8198, 0.8210, "0.8201 ± 0.0003"],
    ["LGBMRanker", 0.8187, 0.8196, "0.8193 ± 0.0004"],
    ["Ensemble (rank average)", 0.8169, 0.8180, "0.8180 ± 0.0004"],
    ["XGBRanker", 0.8161, 0.8176, "0.8168 ± 0.0006"],
    ["Random Forest", 0.8159, 0.8169, "0.8156 ± 0.0004"],
    ["Factorization Machine", 0.8109, 0.8123, "–"],
    ["Logistic Regression", 0.8082, 0.8091, "0.8087 ± 0.0009"],
    ["Naive (class frequency)", 0.7921, 0.7933, "0.7927 ± 0.0006"],
]

dash = {
    "raw_rows": int(raw_rows),
    "clean_rows": int(len(full)),
    "n_customers": int(full["insured_id"].nunique()),
    "classes": list(classes),
    "class_dist": class_dist,
    "class_by_year": {int(y): row.to_dict() for y, row in class_by_year.iterrows()},
    "options": options,
    "ranges": ranges,
    "metrics_reproduced": {k: v["metrics"] for k, v in results.items()},
    "per_class_80": per_class,
    "confusion_80": confusion.to_dict(orient="index"),
    "importance": imp_orig.round(5).to_dict(),
    "comparison": comparison,
    "n_test_80": int(len(te)),
    "versions": {"xgboost": xgboost.__version__, "scikit-learn": sklearn.__version__, "pandas": pd.__version__},
}
(ROOT / "data" / "dashboard.json").write_text(json.dumps(dash, ensure_ascii=False, indent=1, default=float))

# numeric distributions by class (binned, small) for the explore page
dist = {}
for c in ["driver_age", "vehicle_age", "vehicle_value", "power_to_weight_ratio"]:
    s = pd.to_numeric(full[c], errors="coerce")
    lo, hi = s.quantile(0.01), s.quantile(0.99)
    bins = np.linspace(lo, hi, 31)
    tab = pd.crosstab(pd.cut(s.clip(lo, hi), bins, include_lowest=True), full[target]).reindex(columns=classes, fill_value=0)
    dist[c] = {"bins": [float(b) for b in bins], "counts": {k: tab[k].astype(int).tolist() for k in classes}}
(ROOT / "data" / "distributions.json").write_text(json.dumps(dist))

# sample batch file: 200 customers from the 80:20 test set (raw input columns only)
input_cols = ["year"] + candidate_features
te[input_cols].sample(200, random_state=1).to_csv(ROOT / "data" / "sample_customers.csv", index=False)

print("exported. versions:", dash["versions"])
