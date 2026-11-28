"""
CS/SE 4AL3 Group 29 - Early Prediction of Student Dropout and Academic Success
FINAL REPORT analysis script (new file; the progress-report pipeline is untouched).

What it does
------------
1. Rebuilds the same stage-wise feature sets, split (seed 42, 80/20 stratified) and
   models as dropout_pipeline.py, re-fitting each model with the hyperparameters the
   progress pipeline selected (outputs/best_params.json). No re-tuning, so the test
   split stays comparable with the progress report. It checks the refit reproduces
   outputs/results.csv.
2. New experiments for the final report:
     E1 repeated stratified CV (5x5) on all 4,424 students -> mean +/- std macro F1
     E2 engineered features (approval ratios, grade change, ...)
     E3 feature-group ablations (group alone / group removed)
     E4 imbalance handling: class weights vs none vs SMOTE (own small implementation)
     E5 decision-threshold (class-score scaling) tuning for dropout recall
     E6 error analysis (confusion counts, confidence of errors, Enrolled, per course)
     E7 permutation importance at all three stages
     E8 calibration (reliability curve) and group-wise (fairness) checks
Run:  python dropout_pipeline_final.py   (needs data.csv and outputs/best_params.json)
Writes to ./final_outputs
"""
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, cross_val_score, train_test_split)
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

warnings.filterwarnings("ignore")
SEED = 42
OUT = Path("final_outputs")
OUT.mkdir(exist_ok=True)
CLASSES = ["Dropout", "Enrolled", "Graduate"]
LABEL_MAP = {c: i for i, c in enumerate(CLASSES)}
results = {}  # everything numeric we quote in the report is stored here (-> final_numbers.json)

# ------------------------------------------------------------------ data / stages (same as progress)
df = pd.read_csv("data.csv", sep=";")
if df.shape[1] == 1:
    df = pd.read_csv("data.csv", sep=",")
df.columns = df.columns.str.strip()
y = df["Target"].map(LABEL_MAP).values
DROP = ["Target", "Nacionality"]
STAGE2_EXTRA = ["Tuition fees up to date", "Debtor"]
all_feats = [c for c in df.columns if c not in DROP]
sem1 = [c for c in all_feats if "1st sem" in c]
sem2 = [c for c in all_feats if "2nd sem" in c]
stage1 = [c for c in all_feats if c not in sem1 + sem2 + STAGE2_EXTRA]
stage2 = stage1 + STAGE2_EXTRA + sem1
stage3 = stage2 + sem2
STAGES = {"Stage 1 (enrollment)": stage1, "Stage 2 (+sem 1)": stage2, "Stage 3 (+sem 2)": stage3}
SHORT = {"Stage 1 (enrollment)": "Stage 1", "Stage 2 (+sem 1)": "Stage 2", "Stage 3 (+sem 2)": "Stage 3"}
CAT_COLS = ["Marital status", "Application mode", "Course", "Previous qualification",
            "Mother's qualification", "Father's qualification",
            "Mother's occupation", "Father's occupation"]

# ------------------------------------------------------------------ engineered features (E2)
def add_features(d):
    d = d.copy()
    for s, tag in (("1st", "s1"), ("2nd", "s2")):
        enr = d[f"Curricular units {s} sem (enrolled)"].replace(0, np.nan)
        ev = d[f"Curricular units {s} sem (evaluations)"].replace(0, np.nan)
        d[f"approved_ratio_{tag}"] = (d[f"Curricular units {s} sem (approved)"] / enr).fillna(0)
        d[f"eval_ratio_{tag}"] = (d[f"Curricular units {s} sem (evaluations)"] / enr).fillna(0)
        d[f"pass_rate_{tag}"] = (d[f"Curricular units {s} sem (approved)"] / ev).fillna(0)
        d[f"noeval_ratio_{tag}"] = (d[f"Curricular units {s} sem (without evaluations)"] / enr).fillna(0)
    d["total_approved"] = d["Curricular units 1st sem (approved)"] + d["Curricular units 2nd sem (approved)"]
    d["approved_change"] = d["Curricular units 2nd sem (approved)"] - d["Curricular units 1st sem (approved)"]
    d["grade_change"] = d["Curricular units 2nd sem (grade)"] - d["Curricular units 1st sem (grade)"]
    return d

FE1 = [f"{p}_s1" for p in ("approved_ratio", "eval_ratio", "pass_rate", "noeval_ratio")]
FE2 = [f"{p}_s2" for p in ("approved_ratio", "eval_ratio", "pass_rate", "noeval_ratio")]
FE_EXTRA = {"Stage 1 (enrollment)": [],
            "Stage 2 (+sem 1)": FE1,
            "Stage 3 (+sem 2)": FE1 + FE2 + ["total_approved", "approved_change", "grade_change"]}
dfe = add_features(df)

# ------------------------------------------------------------------ preprocessing / models
def make_prep(cols, scale):
    cat = [c for c in CAT_COLS if c in cols]
    num = [c for c in cols if c not in cat]
    if scale:
        return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat),
                                  ("num", StandardScaler(), num)])
    return ColumnTransformer([("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat),
                              ("num", "passthrough", num)])

BP = json.load(open("outputs/best_params.json"))

def build(stage, name, cols, class_weight="balanced"):
    p = {k.replace("clf__", ""): v for k, v in BP.get(f"{stage} | {name}", {}).items()}
    if name == "LogReg":
        est = LogisticRegression(max_iter=3000, class_weight=class_weight, **p)
    elif name == "RandomForest":
        est = RandomForestClassifier(class_weight=class_weight, random_state=SEED, n_jobs=2, **p)
    elif name == "GradBoost":
        est = HistGradientBoostingClassifier(class_weight=class_weight, early_stopping=True,
                                             validation_fraction=0.1, random_state=SEED, **p)
    else:
        est = DummyClassifier(strategy="most_frequent")
    return Pipeline([("prep", make_prep(cols, name == "LogReg")), ("clf", est)])

def mf1(yt, pr):
    return f1_score(yt, pr, average="macro")

def drop_stats(yt, pr):
    p, r, f, _ = precision_recall_fscore_support(yt, pr, labels=[0, 1, 2], zero_division=0)
    return dict(macro_f1=mf1(yt, pr), dropout_recall=r[0], dropout_precision=p[0],
                enrolled_recall=r[1], graduate_recall=r[2])

# ------------------------------------------------------------------ split (same as progress)
idx_train, idx_test = train_test_split(np.arange(len(df)), test_size=0.20, stratify=y, random_state=SEED)
y_train, y_test = y[idx_train], y[idx_test]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
results["split"] = dict(
    n_train=len(idx_train), n_test=len(idx_test),
    train_counts=np.bincount(y_train).tolist(), test_counts=np.bincount(y_test).tolist(),
    train_props=(np.bincount(y_train) / len(y_train)).round(4).tolist(),
    test_props=(np.bincount(y_test) / len(y_test)).round(4).tolist())
print(results["split"])

# ================================================================ E0 refit + reproduce
ref = pd.read_csv("outputs/results.csv")
fitted = {}
for stage, cols in STAGES.items():
    for name in ("LogReg", "RandomForest", "GradBoost"):
        m = build(stage, name, cols).fit(df.iloc[idx_train][cols], y_train)
        fitted[(stage, name)] = m
        pred = m.predict(df.iloc[idx_test][cols])
        old = ref[(ref.stage == stage) & (ref.model == name)]["test_macro_f1"].iloc[0]
        print(f"[E0] {stage:22s}{name:13s} test macroF1 {mf1(y_test, pred):.4f} (progress report: {old:.4f})")
        results.setdefault("reproduce", {})[f"{SHORT[stage]}|{name}"] = [round(mf1(y_test, pred), 4), round(old, 4)]

# ================================================================ E1 repeated CV on all data
rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
rows = []
for stage, cols in STAGES.items():
    for name in ("LogReg", "RandomForest", "GradBoost"):
        s = cross_val_score(build(stage, name, cols), df[cols], y, scoring="f1_macro", cv=rcv, n_jobs=1)
        rows.append(dict(stage=SHORT[stage], model=name, mean=s.mean(), std=s.std(), n=len(s)))
        print(f"[E1] {SHORT[stage]} {name}: {s.mean():.3f} +/- {s.std():.3f}")
    s = cross_val_score(build(stage, "Majority", cols), df[cols], y, scoring="f1_macro", cv=rcv)
    rows.append(dict(stage=SHORT[stage], model="Majority", mean=s.mean(), std=s.std(), n=len(s)))
pd.DataFrame(rows).to_csv(OUT / "repeated_cv.csv", index=False)
results["repeated_cv"] = rows

# ================================================================ E2 engineered features
rows = []
for stage, cols in STAGES.items():
    extra = FE_EXTRA[stage]
    if not extra:
        continue
    cols2 = cols + extra
    for name in ("LogReg", "GradBoost"):
        base_cv = cross_val_score(build(stage, name, cols), df[cols], y, scoring="f1_macro", cv=rcv)
        fe_cv = cross_val_score(build(stage, name, cols2), dfe[cols2], y, scoring="f1_macro", cv=rcv)
        m = build(stage, name, cols2).fit(dfe.iloc[idx_train][cols2], y_train)
        t = drop_stats(y_test, m.predict(dfe.iloc[idx_test][cols2]))
        rows.append(dict(stage=SHORT[stage], model=name, n_new=len(extra), cv_base=base_cv.mean(), cv_fe=fe_cv.mean(),
                         cv_diff_mean=(fe_cv - base_cv).mean(), cv_diff_std=(fe_cv - base_cv).std(),
                         test_base=mf1(y_test, fitted[(stage, name)].predict(df.iloc[idx_test][cols])),
                         test_fe=t["macro_f1"], test_fe_dropout_recall=t["dropout_recall"]))
        print("[E2]", rows[-1])
pd.DataFrame(rows).to_csv(OUT / "feature_engineering.csv", index=False)
results["feature_engineering"] = rows

# ================================================================ E3 feature-group ablations
def groups_for(stage_cols):
    g = {}
    pick = lambda pred: [c for c in stage_cols if pred(c)]
    g["Demographics"] = pick(lambda c: c in ["Marital status", "Gender", "Age at enrollment", "International",
                                             "Displaced", "Educational special needs"])
    g["Application / course"] = pick(lambda c: c in ["Application mode", "Application order", "Course",
                                                     "Daytime/evening attendance"])
    g["Prior education"] = pick(lambda c: c in ["Previous qualification", "Previous qualification (grade)", "Admission grade"])
    g["Parents"] = pick(lambda c: "Mother" in c or "Father" in c)
    g["Scholarship"] = pick(lambda c: c == "Scholarship holder")
    g["Macro-economic"] = pick(lambda c: c in ["Unemployment rate", "Inflation rate", "GDP"])
    g["Payment status"] = pick(lambda c: c in STAGE2_EXTRA)
    g["Sem 1 units approved"] = pick(lambda c: "1st sem" in c and "(approved)" in c)
    g["Sem 1 grade"] = pick(lambda c: "1st sem" in c and "(grade)" in c)
    g["Sem 1 other units"] = pick(lambda c: "1st sem" in c and not ("(approved)" in c or "(grade)" in c))
    g["Sem 2 units approved"] = pick(lambda c: "2nd sem" in c and "(approved)" in c)
    g["Sem 2 grade"] = pick(lambda c: "2nd sem" in c and "(grade)" in c)
    g["Sem 2 other units"] = pick(lambda c: "2nd sem" in c and not ("(approved)" in c or "(grade)" in c))
    return {k: v for k, v in g.items() if v}

cv2 = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)
rows = []
cols = stage3
base = cross_val_score(build("Stage 3 (+sem 2)", "GradBoost", cols), df[cols], y, scoring="f1_macro", cv=cv2).mean()
G = groups_for(cols)
assert sorted(sum(G.values(), [])) == sorted(cols), "groups must partition the stage-3 features"
for gname, gcols in G.items():
    alone = cross_val_score(build("Stage 3 (+sem 2)", "GradBoost", gcols), df[gcols], y, scoring="f1_macro", cv=cv2).mean()
    rest = [c for c in cols if c not in gcols]
    wo = cross_val_score(build("Stage 3 (+sem 2)", "GradBoost", rest), df[rest], y, scoring="f1_macro", cv=cv2).mean()
    rows.append(dict(group=gname, n_features=len(gcols), alone=alone, without=wo, drop=base - wo))
    print(f"[E3] {gname:24s} n={len(gcols):2d} alone={alone:.3f} without={wo:.3f}")
abl = pd.DataFrame(rows)
abl["full_model"] = base
abl.to_csv(OUT / "ablation_stage3.csv", index=False)
results["ablation_stage3"] = rows
results["ablation_full"] = base

# ================================================================ E4 imbalance handling
def smote(X, yv, k=5, seed=SEED):
    """Minimal SMOTE: oversample each minority class to the majority-class size by interpolating
    between a sample and one of its k nearest same-class neighbours (in the encoded feature space)."""
    rng = np.random.RandomState(seed)
    classes, counts = np.unique(yv, return_counts=True)
    target = counts.max()
    Xs, ys = [X], [yv]
    for c, n in zip(classes, counts):
        if n == target:
            continue
        Xc = X[yv == c]
        nn = NearestNeighbors(n_neighbors=min(k + 1, len(Xc))).fit(Xc)
        neigh = nn.kneighbors(Xc, return_distance=False)[:, 1:]
        base_i = rng.randint(0, len(Xc), target - n)
        nb = neigh[base_i, rng.randint(0, neigh.shape[1], target - n)]
        lam = rng.rand(target - n, 1)
        Xs.append(Xc[base_i] + lam * (Xc[nb] - Xc[base_i]))
        ys.append(np.full(target - n, c))
    return np.vstack(Xs), np.concatenate(ys)

def fit_smote(stage, name, cols, Xtr, ytr):
    pipe = build(stage, name, cols, class_weight=None)
    prep = pipe.named_steps["prep"].fit(Xtr)
    Xt = prep.transform(Xtr)
    Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
    Xr, yr = smote(Xt, np.asarray(ytr))
    clf = clone(pipe.named_steps["clf"]).fit(Xr, yr)
    return prep, clf

def pred_smote(prep, clf, X):
    Xt = prep.transform(X)
    Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
    return clf.predict_proba(Xt)

rows = []
for stage, cols in STAGES.items():
    Xtr, Xte = df.iloc[idx_train][cols], df.iloc[idx_test][cols]
    for name in ("LogReg", "GradBoost"):
        out = {}
        for variant in ("class weights", "none", "SMOTE"):
            if variant == "SMOTE":
                oof = np.zeros((len(y_train), 3))
                for tr, va in cv.split(Xtr, y_train):
                    pr, cl = fit_smote(stage, name, cols, Xtr.iloc[tr], y_train[tr])
                    oof[va] = pred_smote(pr, cl, Xtr.iloc[va])
                cvf1 = mf1(y_train, oof.argmax(1))
                pr, cl = fit_smote(stage, name, cols, Xtr, y_train)
                tp = pred_smote(pr, cl, Xte).argmax(1)
            else:
                cw = "balanced" if variant == "class weights" else None
                pipe = build(stage, name, cols, class_weight=cw)
                cvf1 = mf1(y_train, cross_val_predict(clone(pipe), Xtr, y_train, cv=cv))
                tp = pipe.fit(Xtr, y_train).predict(Xte)
            st = drop_stats(y_test, tp)
            rows.append(dict(stage=SHORT[stage], model=name, variant=variant, cv_macro_f1=cvf1, **st))
            print("[E4]", SHORT[stage], name, variant, round(cvf1, 3), round(st["macro_f1"], 3), round(st["dropout_recall"], 3))
pd.DataFrame(rows).to_csv(OUT / "imbalance.csv", index=False)
results["imbalance"] = rows

# ================================================================ E5 threshold (class-score scaling)
# Multiply the predicted Dropout probability by a factor w before argmax; w>1 favours Dropout.
# w is chosen on out-of-fold training predictions only, never on the test set.
W = np.round(np.arange(0.6, 3.01, 0.1), 2)
def scaled_pred(P, w):
    Q = P.copy()
    Q[:, 0] *= w
    return Q.argmax(1)

rows, curves = [], {}
for stage, cols in STAGES.items():
    Xtr, Xte = df.iloc[idx_train][cols], df.iloc[idx_test][cols]
    m = fitted[(stage, "GradBoost")]
    oof = cross_val_predict(clone(m), Xtr, y_train, cv=cv, method="predict_proba")
    Pte = m.predict_proba(Xte)
    oof_f1 = [mf1(y_train, scaled_pred(oof, w)) for w in W]
    w_best = W[int(np.argmax(oof_f1))]
    # recall-priority operating point: smallest w whose OOF dropout recall >= 0.80
    rec = [drop_stats(y_train, scaled_pred(oof, w))["dropout_recall"] for w in W]
    ok = [w for w, r in zip(W, rec) if r >= 0.80]
    w_rec = ok[0] if ok else W[-1]
    for label, w in (("default (w=1)", 1.0), ("best OOF macro F1", w_best), ("OOF dropout recall >= .80", w_rec)):
        st = drop_stats(y_test, scaled_pred(Pte, w))
        rows.append(dict(stage=SHORT[stage], setting=label, w=float(w), **st))
        print("[E5]", SHORT[stage], label, w, {k: round(v, 3) for k, v in st.items()})
    curves[stage] = [(w, drop_stats(y_test, scaled_pred(Pte, w))) for w in W]
pd.DataFrame(rows).to_csv(OUT / "threshold_tuning.csv", index=False)
results["threshold"] = rows

fig, ax = plt.subplots(figsize=(4.6, 3.4))
for stage, cv_ in curves.items():
    ax.plot([c[1]["dropout_recall"] for c in cv_], [c[1]["dropout_precision"] for c in cv_], marker=".", label=SHORT[stage])
ax.set_xlabel("Dropout recall (test)"); ax.set_ylabel("Dropout precision (test)")
ax.set_title("Recall/precision trade-off (GradBoost)", fontsize=9); ax.legend(fontsize=8); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT / "threshold_tradeoff.png", dpi=200); plt.close()

# ================================================================ E6 error analysis
test_df = df.iloc[idx_test].reset_index(drop=True)
err_rows = {}
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
for ax, (stage, cols) in zip(axes, STAGES.items()):
    m = fitted[(stage, "GradBoost")]
    P = m.predict_proba(df.iloc[idx_test][cols]); pr = P.argmax(1)
    cm = confusion_matrix(y_test, pr, labels=[0, 1, 2])
    err_rows[SHORT[stage]] = dict(confusion=cm.tolist(), accuracy=float((pr == y_test).mean()))
    conf = P.max(1)
    ok = pr == y_test
    ax.hist([conf[ok], conf[~ok]], bins=np.linspace(0.33, 1, 15), label=["correct", "wrong"], color=["#27ae60", "#c0392b"])
    ax.set_title(SHORT[stage], fontsize=9); ax.set_xlabel("max predicted probability")
    err_rows[SHORT[stage]].update(
        mean_conf_correct=float(conf[ok].mean()), mean_conf_wrong=float(conf[~ok].mean()),
        n_wrong=int((~ok).sum()), n_wrong_conf_ge_80=int(((~ok) & (conf >= .8)).sum()),
        n_conf_ge_80=int((conf >= .8).sum()),
        acc_conf_ge_80=float(ok[conf >= .8].mean()) if (conf >= .8).any() else None,
        frac_errors_involving_enrolled=float((((pr == 1) | (y_test == 1)) & ~ok).sum() / (~ok).sum()))
    print("[E6]", SHORT[stage], err_rows[SHORT[stage]])
axes[0].set_ylabel("test students"); axes[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "error_confidence.png", dpi=200); plt.close()
results["errors"] = err_rows

# Stage-3 deep dive: Enrolled students and missed dropouts, compared on key features
m3 = fitted[("Stage 3 (+sem 2)", "GradBoost")]
P3 = m3.predict_proba(df.iloc[idx_test][stage3]); pr3 = P3.argmax(1)
key = ["Curricular units 1st sem (approved)", "Curricular units 2nd sem (approved)",
       "Curricular units 2nd sem (grade)", "Curricular units 2nd sem (without evaluations)",
       "Tuition fees up to date", "Age at enrollment", "Admission grade", "Scholarship holder"]
def profile(mask):
    return {k: float(test_df.loc[mask, k].mean()) for k in key} | {"n": int(mask.sum())}
prof = {
    "Enrolled correct": profile((y_test == 1) & (pr3 == 1)),
    "Enrolled -> Graduate": profile((y_test == 1) & (pr3 == 2)),
    "Enrolled -> Dropout": profile((y_test == 1) & (pr3 == 0)),
    "Dropout correct": profile((y_test == 0) & (pr3 == 0)),
    "Dropout missed (-> Enrolled/Graduate)": profile((y_test == 0) & (pr3 != 0)),
    "Graduate correct": profile((y_test == 2) & (pr3 == 2)),
    "Graduate -> Enrolled": profile((y_test == 2) & (pr3 == 1)),
}
pd.DataFrame(prof).T.to_csv(OUT / "error_profiles_stage3.csv")
results["profiles_stage3"] = prof
print(pd.DataFrame(prof).T.round(2).to_string())

# Stage-2: what separates missed dropouts?
m2 = fitted[("Stage 2 (+sem 1)", "GradBoost")]
pr2 = m2.predict(df.iloc[idx_test][stage2])
key2 = [k for k in key if "2nd" not in k]
prof2 = {n: {k: float(test_df.loc[mk, k].mean()) for k in key2} | {"n": int(mk.sum())} for n, mk in {
    "Dropout correct": (y_test == 0) & (pr2 == 0),
    "Dropout missed": (y_test == 0) & (pr2 != 0),
    "Graduate correct": (y_test == 2) & (pr2 == 2),
    "Graduate -> Dropout (false alarm)": (y_test == 2) & (pr2 == 0)}.items()}
pd.DataFrame(prof2).T.to_csv(OUT / "error_profiles_stage2.csv")
results["profiles_stage2"] = prof2

# Error rate by course (stage 3), courses with >= 25 test students
test_df["pred3"] = pr3; test_df["y"] = y_test
crs = test_df.groupby("Course").apply(lambda d: pd.Series(dict(
    n=len(d), acc=(d.pred3 == d.y).mean(), dropout_rate=(d.y == 0).mean(), enrolled_rate=(d.y == 1).mean())))
crs = crs[crs.n >= 25].sort_values("acc")
crs.to_csv(OUT / "error_by_course_stage3.csv")
results["by_course"] = crs.round(3).reset_index().to_dict("records")
print(crs.round(3))

# Confusion matrices as counts + normalised (stage 3, all models) for model comparison
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
for ax, name in zip(axes, ("LogReg", "RandomForest", "GradBoost")):
    mm = fitted[("Stage 3 (+sem 2)", name)]
    ConfusionMatrixDisplay.from_predictions(y_test, mm.predict(df.iloc[idx_test][stage3]), display_labels=CLASSES,
                                            normalize="true", ax=ax, colorbar=False, values_format=".2f")
    ax.set_title(f"Stage 3 {name}", fontsize=9)
plt.tight_layout(); plt.savefig(OUT / "confusion_stage3_models.png", dpi=200); plt.close()

# ================================================================ E7 permutation importance, all stages
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
imp_out = {}
for ax, (stage, cols) in zip(axes, STAGES.items()):
    m = fitted[(stage, "GradBoost")]
    pi = permutation_importance(m, df.iloc[idx_test][cols], y_test, scoring="f1_macro",
                                n_repeats=10, random_state=SEED, n_jobs=1)
    s = pd.Series(pi.importances_mean, index=cols).sort_values()
    imp_out[SHORT[stage]] = s.tail(8)[::-1].round(4).to_dict()
    s.tail(8).rename(lambda c: c.replace("Curricular units ", "CU ")).plot(kind="barh", ax=ax)
    ax.set_title(SHORT[stage], fontsize=9); ax.set_xlabel("drop in test macro F1"); ax.tick_params(labelsize=7)
plt.tight_layout(); plt.savefig(OUT / "permutation_importance_all_stages.png", dpi=200); plt.close()
results["perm_importance"] = imp_out
print(imp_out)

# ================================================================ E8 calibration + fairness (stage 3 & 2 GradBoost)
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
cal = {}
for ax, (stage, cols) in zip(axes, STAGES.items()):
    m = fitted[(stage, "GradBoost")]
    P = m.predict_proba(df.iloc[idx_test][cols])
    fr, mp = calibration_curve((y_test == 0).astype(int), P[:, 0], n_bins=8, strategy="quantile")
    ax.plot([0, 1], [0, 1], "k--", lw=1); ax.plot(mp, fr, marker="o")
    ax.set_title(f"{SHORT[stage]}: P(Dropout)", fontsize=9); ax.set_xlabel("mean predicted"); ax.set_ylabel("observed fraction")
    cal[SHORT[stage]] = dict(ece_dropout=float(np.mean(np.abs(fr - mp))))
plt.tight_layout(); plt.savefig(OUT / "calibration.png", dpi=200); plt.close()
results["calibration"] = cal
print(cal)

fair = []
age_bin = pd.cut(test_df["Age at enrollment"], [0, 19, 24, 100], labels=["<=19", "20-24", ">=25"])
groups = {"Gender": test_df["Gender"].map({0: "female", 1: "male"}),
          "Scholarship": test_df["Scholarship holder"].map({0: "no", 1: "yes"}),
          "Age": age_bin.astype(str),
          "Displaced": test_df["Displaced"].map({0: "no", 1: "yes"}),
          "International": test_df["International"].map({0: "no", 1: "yes"})}
for stage in ("Stage 1 (enrollment)", "Stage 3 (+sem 2)"):
    cols = STAGES[stage]
    pr = fitted[(stage, "GradBoost")].predict(df.iloc[idx_test][cols])
    for gname, gser in groups.items():
        for lv in sorted(gser.unique()):
            mk = (gser == lv).values
            if mk.sum() < 20:
                continue
            yt, pp = y_test[mk], pr[mk]
            dr = float((pp[yt == 0] == 0).mean()) if (yt == 0).any() else np.nan
            # false-positive rate for the Dropout flag among non-dropouts
            fpr = float((pp[yt != 0] == 0).mean()) if (yt != 0).any() else np.nan
            fair.append(dict(stage=SHORT[stage], attribute=gname, group=lv, n=int(mk.sum()),
                             base_dropout_rate=float((yt == 0).mean()), dropout_recall=dr, dropout_flag_fpr=fpr,
                             flagged_rate=float((pp == 0).mean()), accuracy=float((pp == yt).mean())))
fair = pd.DataFrame(fair)
fair.to_csv(OUT / "fairness.csv", index=False)
results["fairness"] = fair.round(3).to_dict("records")
print(fair.round(3).to_string())

json.dump(results, open(OUT / "final_numbers.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("Done. See ./final_outputs/")
