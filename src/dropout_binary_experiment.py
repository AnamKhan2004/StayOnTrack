"""
CS/SE 4AL3 Group 29 - Binary formulation experiment (Dropout vs Not dropout).

Merges Enrolled and Graduate into one "Not dropout" class (the binary fallback in our
proposal) and repeats the stage-wise comparison. Uses the same stage feature sets, the same
80/20 split (seed 42) and the same tuned hyperparameters as the 3-class pipeline
(outputs/best_params.json), so it is directly comparable. No new tuning.

Also reports the 3-class gradient boosting model collapsed to the same binary decision
(predict Dropout iff the arg max class is Dropout), as a fair reference.

Run:  python dropout_binary_experiment.py     (needs data.csv and outputs/best_params.json)
Writes ./final_outputs/binary_results.csv and binary_numbers.json
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

warnings.filterwarnings("ignore")
SEED = 42
OUT = Path("final_outputs"); OUT.mkdir(exist_ok=True)

df = pd.read_csv("data.csv", sep=";")
if df.shape[1] == 1:
    df = pd.read_csv("data.csv", sep=",")
df.columns = df.columns.str.strip()
y3 = df["Target"].map({"Dropout": 0, "Enrolled": 1, "Graduate": 2}).values
yb = (y3 == 0).astype(int)                      # 1 = Dropout, 0 = Not dropout

DROP = ["Target", "Nacionality"]
STAGE2_EXTRA = ["Tuition fees up to date", "Debtor"]
all_feats = [c for c in df.columns if c not in DROP]
sem1 = [c for c in all_feats if "1st sem" in c]
sem2 = [c for c in all_feats if "2nd sem" in c]
stage1 = [c for c in all_feats if c not in sem1 + sem2 + STAGE2_EXTRA]
STAGES = {"Stage 1": stage1, "Stage 2": stage1 + STAGE2_EXTRA + sem1, "Stage 3": stage1 + STAGE2_EXTRA + sem1 + sem2}
KEY = {"Stage 1": "Stage 1 (enrollment)", "Stage 2": "Stage 2 (+sem 1)", "Stage 3": "Stage 3 (+sem 2)"}
CAT_COLS = ["Marital status", "Application mode", "Course", "Previous qualification",
            "Mother's qualification", "Father's qualification", "Mother's occupation", "Father's occupation"]
BP = json.load(open("outputs/best_params.json"))


def prep(cols, scale):
    cat = [c for c in CAT_COLS if c in cols]; num = [c for c in cols if c not in cat]
    if scale:
        return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat), ("num", StandardScaler(), num)])
    return ColumnTransformer([("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat),
                              ("num", "passthrough", num)])


def build(stage, name, cols):
    p = {k.replace("clf__", ""): v for k, v in BP.get(f"{KEY[stage]} | {name}", {}).items()}
    if name == "LogReg":
        est = LogisticRegression(max_iter=3000, class_weight="balanced", **p)
    elif name == "RandomForest":
        est = RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=2, **p)
    elif name == "GradBoost":
        est = HistGradientBoostingClassifier(class_weight="balanced", early_stopping=True,
                                             validation_fraction=0.1, random_state=SEED, **p)
    else:
        est = DummyClassifier(strategy="most_frequent")
    return Pipeline([("prep", prep(cols, name == "LogReg")), ("clf", est)])


def metrics(yt, pred, score=None):
    d = dict(accuracy=accuracy_score(yt, pred), balanced_acc=balanced_accuracy_score(yt, pred),
             macro_f1=f1_score(yt, pred, average="macro"),
             dropout_precision=precision_score(yt, pred, zero_division=0),
             dropout_recall=recall_score(yt, pred, zero_division=0),
             dropout_f1=f1_score(yt, pred, zero_division=0))
    d["auc"] = roc_auc_score(yt, score) if score is not None else np.nan
    return d


idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.20, stratify=y3, random_state=SEED)
ytr, yte = yb[idx_tr], yb[idx_te]
print("train dropout share", ytr.mean().round(4), "test dropout share", yte.mean().round(4),
      "counts train", np.bincount(ytr), "test", np.bincount(yte))
rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)

rows = []
for stage, cols in STAGES.items():
    Xtr, Xte = df.iloc[idx_tr][cols], df.iloc[idx_te][cols]
    for name in ("Majority", "LogReg", "RandomForest", "GradBoost"):
        m = build(stage, name, cols).fit(Xtr, ytr)
        pred = m.predict(Xte)
        score = m.predict_proba(Xte)[:, 1] if name != "Majority" else None
        r = metrics(yte, pred, score)
        cv = cross_validate(build(stage, name, cols), df[cols], yb, cv=rcv,
                            scoring={"f1": "f1_macro", "auc": "roc_auc"}, n_jobs=1)
        r.update(stage=stage, model=name, formulation="binary",
                 cv_macro_f1=cv["test_f1"].mean(), cv_macro_f1_std=cv["test_f1"].std(),
                 cv_auc=cv["test_auc"].mean() if name != "Majority" else np.nan)
        rows.append(r); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})

    # reference: 3-class gradient boosting collapsed to the binary decision
    p3 = {k.replace("clf__", ""): v for k, v in BP[f"{KEY[stage]} | GradBoost"].items()}
    m3 = Pipeline([("prep", prep(cols, False)),
                   ("clf", HistGradientBoostingClassifier(class_weight="balanced", early_stopping=True,
                                                          validation_fraction=0.1, random_state=SEED, **p3))])
    m3.fit(Xtr, y3[idx_tr])
    P = m3.predict_proba(Xte)
    pred = (P.argmax(1) == 0).astype(int)
    r = metrics(yte, pred, P[:, 0])
    r.update(stage=stage, model="GradBoost (3-class, collapsed)", formulation="3-class collapsed",
             cv_macro_f1=np.nan, cv_macro_f1_std=np.nan, cv_auc=np.nan)
    rows.append(r); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})

res = pd.DataFrame(rows)
res.to_csv(OUT / "binary_results.csv", index=False)

# confusion counts for binary gradient boosting at each stage
conf = {}
for stage, cols in STAGES.items():
    m = build(stage, "GradBoost", cols).fit(df.iloc[idx_tr][cols], ytr)
    conf[stage] = confusion_matrix(yte, m.predict(df.iloc[idx_te][cols]), labels=[0, 1]).tolist()
json.dump(dict(confusion_binary_gradboost=conf), open(OUT / "binary_numbers.json", "w"), indent=1)
print(conf)
print("Done.")
