"""
PROJECT 1 — Probability of Default (PD) Model & Credit Risk Scorecard
=====================================================================
Dataset : Statlog (German Credit) — 1,000 loan applications, 20 attributes
Source  : UCI Machine Learning Repository (public, academic-standard benchmark)

Method follows standard retail-credit scorecard practice (Siddiqi framework):
    1. Coarse-classing every attribute into bins
    2. Weight of Evidence (WOE) transformation of each bin
    3. Information Value (IV) for feature selection
    4. Logistic regression on WOE-transformed features
    5. Scaling log-odds into a points-based scorecard (PDO method)
    6. Validation: AUC / Gini / KS statistic
    7. Risk grading + expected loss by grade (portfolio cut-off analysis)

Target convention: default = 1 (bad), non-default = 0 (good)
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

RANDOM_STATE = 42
pd.set_option("display.width", 200)

# ----------------------------------------------------------------------------
# 1. LOAD & PREPARE
# ----------------------------------------------------------------------------
df = pd.read_csv("german_credit.csv")

# Dataset ships 1 = good, 0 = bad. Flip so we model probability of DEFAULT.
df["default"] = 1 - df["credit_risk"]
df = df.drop(columns=["credit_risk"])

TARGET = "default"
features = [c for c in df.columns if c != TARGET]

train, test = train_test_split(
    df, test_size=0.30, random_state=RANDOM_STATE, stratify=df[TARGET]
)

print("=" * 78)
print("1. DATA")
print("=" * 78)
print(f"Total applications      : {len(df):,}")
print(f"Train / Test split      : {len(train):,} / {len(test):,}")
print(f"Overall default rate    : {df[TARGET].mean():.2%}")
print(f"Train default rate      : {train[TARGET].mean():.2%}")
print(f"Test  default rate      : {test[TARGET].mean():.2%}")

# ----------------------------------------------------------------------------
# 2. BINNING  (numeric -> quantile bins; categorical -> as-is)
# ----------------------------------------------------------------------------
NUMERIC = ["duration", "amount", "age", "installment_rate",
           "present_residence", "number_credits", "people_liable"]

bin_edges = {}


def make_bins(series, n_bins=5):
    """Quantile-based coarse classing. Returns the interior cut points."""
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    edges = sorted(set(np.quantile(series, qs)))
    return [-np.inf] + edges + [np.inf]


def apply_bins(frame):
    out = pd.DataFrame(index=frame.index)
    for col in features:
        if col in NUMERIC and frame[col].nunique() > 5:
            out[col] = pd.cut(frame[col], bins=bin_edges[col]).astype(str)
        else:
            out[col] = frame[col].astype(str)
    return out


for col in NUMERIC:
    if train[col].nunique() > 5:
        bin_edges[col] = make_bins(train[col])

train_binned = apply_bins(train)
test_binned = apply_bins(test)

# ----------------------------------------------------------------------------
# 3. WEIGHT OF EVIDENCE + INFORMATION VALUE
# ----------------------------------------------------------------------------
#   WOE = ln( %Goods_in_bin / %Bads_in_bin )   -> higher WOE = lower risk
#   IV  = SUM ( %Goods - %Bads ) * WOE
# ----------------------------------------------------------------------------
y_train = train[TARGET].values
tot_bad = y_train.sum()
tot_good = len(y_train) - tot_bad

woe_maps = {}
iv_rows = []
bin_detail = []

for col in features:
    g = pd.DataFrame({"bin": train_binned[col], "y": y_train})
    agg = g.groupby("bin", observed=True)["y"].agg(["count", "sum"])
    agg.columns = ["n", "bad"]
    agg["good"] = agg["n"] - agg["bad"]

    # 0.5 continuity correction stops ln(0) blowing up in sparse bins
    agg["dist_good"] = (agg["good"] + 0.5) / (tot_good + 0.5 * len(agg))
    agg["dist_bad"] = (agg["bad"] + 0.5) / (tot_bad + 0.5 * len(agg))
    agg["woe"] = np.log(agg["dist_good"] / agg["dist_bad"])
    agg["iv_part"] = (agg["dist_good"] - agg["dist_bad"]) * agg["woe"]
    agg["bad_rate"] = agg["bad"] / agg["n"]

    woe_maps[col] = agg["woe"].to_dict()
    iv_rows.append({"feature": col, "iv": agg["iv_part"].sum(), "n_bins": len(agg)})

    for b, r in agg.iterrows():
        bin_detail.append({
            "feature": col, "bin": b, "n": int(r["n"]), "bad": int(r["bad"]),
            "bad_rate": r["bad_rate"], "woe": r["woe"],
        })

iv_table = pd.DataFrame(iv_rows).sort_values("iv", ascending=False).reset_index(drop=True)


def iv_strength(v):
    if v < 0.02:
        return "Not predictive"
    if v < 0.10:
        return "Weak"
    if v < 0.30:
        return "Medium"
    if v < 0.50:
        return "Strong"
    return "Suspiciously strong"


iv_table["predictive_power"] = iv_table["iv"].apply(iv_strength)

print()
print("=" * 78)
print("2. INFORMATION VALUE — feature ranking")
print("=" * 78)
print(iv_table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# Keep anything at least 'Weak' — standard practice drops IV < 0.02
SELECTED = iv_table.loc[iv_table["iv"] >= 0.02, "feature"].tolist()
print(f"\nFeatures retained (IV >= 0.02): {len(SELECTED)} of {len(features)}")

# ----------------------------------------------------------------------------
# 4. WOE TRANSFORM + LOGISTIC REGRESSION
# ----------------------------------------------------------------------------
def to_woe(binned, cols):
    out = pd.DataFrame(index=binned.index)
    for c in cols:
        # unseen bin in test -> WOE 0 (neutral), standard fallback
        out[c] = binned[c].map(woe_maps[c]).fillna(0.0)
    return out


X_train = to_woe(train_binned, SELECTED)
X_test = to_woe(test_binned, SELECTED)
y_test = test[TARGET].values

model = LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_STATE)
model.fit(X_train, y_train)

pd_train = model.predict_proba(X_train)[:, 1]
pd_test = model.predict_proba(X_test)[:, 1]

# ----------------------------------------------------------------------------
# 5. VALIDATION — AUC / Gini / KS
# ----------------------------------------------------------------------------
def ks_stat(y, p):
    """Kolmogorov-Smirnov: max separation between good and bad CDFs."""
    fpr, tpr, _ = roc_curve(y, p)
    return np.max(tpr - fpr)


auc_tr, auc_te = roc_auc_score(y_train, pd_train), roc_auc_score(y_test, pd_test)
ks_tr, ks_te = ks_stat(y_train, pd_train), ks_stat(y_test, pd_test)

print()
print("=" * 78)
print("3. MODEL PERFORMANCE")
print("=" * 78)
print(f"{'Metric':<12}{'Train':>12}{'Test':>12}")
print("-" * 36)
print(f"{'AUC':<12}{auc_tr:>12.4f}{auc_te:>12.4f}")
print(f"{'Gini':<12}{2*auc_tr-1:>12.4f}{2*auc_te-1:>12.4f}")
print(f"{'KS':<12}{ks_tr:>12.4f}{ks_te:>12.4f}")
print(f"\nOverfit gap (train-test AUC): {auc_tr - auc_te:.4f}")

# ----------------------------------------------------------------------------
# 6. POINTS-BASED SCORECARD
# ----------------------------------------------------------------------------
#   Score = Offset + Factor * ln(odds_good)
#   Factor = PDO / ln(2)      Offset = BaseScore - Factor * ln(BaseOdds)
# ----------------------------------------------------------------------------
PDO = 20          # points to double the odds
BASE_SCORE = 600  # score at base odds
BASE_ODDS = 50    # 50:1 good:bad at the base score

factor = PDO / np.log(2)
offset = BASE_SCORE - factor * np.log(BASE_ODDS)
n_feat = len(SELECTED)
intercept = model.intercept_[0]

scorecard = []
for i, col in enumerate(SELECTED):
    beta = model.coef_[0][i]
    for b, woe in woe_maps[col].items():
        # negative sign: model predicts default, score rises with creditworthiness
        pts = -(beta * woe + intercept / n_feat) * factor + offset / n_feat
        scorecard.append({"feature": col, "bin": b, "woe": round(woe, 4),
                          "coefficient": round(beta, 4), "points": int(round(pts))})

scorecard_df = pd.DataFrame(scorecard)


def score_rows(binned):
    lookup = {(r.feature, r.bin): r.points for r in scorecard_df.itertuples()}
    default_pts = int(round(offset / n_feat))
    totals = []
    for _, row in binned.iterrows():
        totals.append(sum(lookup.get((c, row[c]), default_pts) for c in SELECTED))
    return np.array(totals)


test_scores = score_rows(test_binned)

print()
print("=" * 78)
print("4. SCORECARD SCALING")
print("=" * 78)
print(f"PDO={PDO}, Base Score={BASE_SCORE} at {BASE_ODDS}:1 odds")
print(f"Factor={factor:.4f}  Offset={offset:.4f}")
print(f"Test score range: {test_scores.min()} – {test_scores.max()} "
      f"(mean {test_scores.mean():.0f})")

# ----------------------------------------------------------------------------
# 7. RISK GRADING + EXPECTED LOSS
# ----------------------------------------------------------------------------
res = pd.DataFrame({"score": test_scores, "actual_default": y_test, "pd": pd_test})
res["grade"] = pd.qcut(res["score"], 5, labels=["E (worst)", "D", "C", "B", "A (best)"])

grade_tbl = res.groupby("grade", observed=True).agg(
    accounts=("actual_default", "size"),
    defaults=("actual_default", "sum"),
    actual_dr=("actual_default", "mean"),
    predicted_pd=("pd", "mean"),
    avg_score=("score", "mean"),
).reindex(["A (best)", "B", "C", "D", "E (worst)"])

# Expected Loss = PD x LGD x EAD  (Basel formulation)
LGD = 0.45   # Basel Foundation IRB unsecured retail benchmark
EAD = 250000  # assumed average exposure per account, INR
grade_tbl["expected_loss_inr"] = (grade_tbl["predicted_pd"] * LGD * EAD
                                  * grade_tbl["accounts"]).round(0)

print()
print("=" * 78)
print("5. RISK GRADES (test set) — rank-ordering check")
print("=" * 78)
print(grade_tbl.to_string(float_format=lambda x: f"{x:,.4f}"))

# Cut-off analysis: what happens if we decline the bottom grades?
print()
print("=" * 78)
print("6. CUT-OFF ANALYSIS — approve above score X")
print("=" * 78)
print(f"{'Cutoff':>8}{'Approved':>10}{'Approval%':>11}{'BadRate%':>10}{'BadsAvoided':>13}")
print("-" * 52)
for cut in np.percentile(test_scores, [0, 10, 20, 30, 40, 50]):
    keep = res[res["score"] >= cut]
    avoided = int(res["actual_default"].sum() - keep["actual_default"].sum())
    print(f"{cut:>8.0f}{len(keep):>10}{len(keep)/len(res)*100:>10.1f}%"
          f"{keep['actual_default'].mean()*100:>9.1f}%{avoided:>13}")

# ----------------------------------------------------------------------------
# 8. EXPORT
# ----------------------------------------------------------------------------
iv_table.to_csv("output_iv_table.csv", index=False)
scorecard_df.sort_values(["feature", "points"]).to_csv("output_scorecard.csv", index=False)
pd.DataFrame(bin_detail).to_csv("output_bin_detail.csv", index=False)
grade_tbl.to_csv("output_risk_grades.csv")

summary = {
    "n_applications": len(df),
    "default_rate": round(float(df[TARGET].mean()), 4),
    "features_screened": len(features),
    "features_retained": len(SELECTED),
    "auc_train": round(float(auc_tr), 4), "auc_test": round(float(auc_te), 4),
    "gini_test": round(float(2 * auc_te - 1), 4), "ks_test": round(float(ks_te), 4),
    "score_min": int(test_scores.min()), "score_max": int(test_scores.max()),
}
pd.DataFrame([summary]).to_csv("output_summary.csv", index=False)

print()
print("=" * 78)
print("HEADLINE NUMBERS FOR RESUME")
print("=" * 78)
for k, v in summary.items():
    print(f"  {k:<20}: {v}")
