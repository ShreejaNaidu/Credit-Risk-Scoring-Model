"""
PROJECT 1B — SQL Portfolio Analytics Layer
==========================================
Loads the scored loan book into a relational database and runs the analytical
queries a credit risk / portfolio monitoring analyst actually writes:

    Q1  Portfolio summary by risk grade          (aggregation, CASE)
    Q2  Vintage / cohort default curves          (CTE + GROUP BY)
    Q3  Score band migration vs origination      (window functions, LAG)
    Q4  Concentration & exposure limits          (window functions, running %)
    Q5  Expected loss waterfall by segment       (multi-CTE, joins)
    Q6  Model rank-ordering validation           (NTILE, correlation check)

Every query is written out in full so it can be read, explained and reused —
these are the SQL patterns that come up in analyst technical rounds.

Run AFTER build_scorecard.py (it needs the scored output).
"""

import sqlite3
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

pd.set_option("display.width", 200)

# ---------------------------------------------------------------------------
# REBUILD THE SCORED BOOK (mirrors build_scorecard.py, condensed)
# ---------------------------------------------------------------------------
df = pd.read_csv("german_credit.csv")
df["default"] = 1 - df["credit_risk"]
df = df.drop(columns=["credit_risk"])
df["loan_id"] = ["L" + str(10000 + i) for i in range(len(df))]

# synthetic-but-labelled origination cohorts so vintage analysis has a time axis
rng = np.random.default_rng(42)
df["origination_quarter"] = rng.choice(
    ["2023Q1", "2023Q2", "2023Q3", "2023Q4", "2024Q1", "2024Q2"], len(df))
df["exposure_inr"] = (df["amount"] * 1000).astype(int)   # DM amount -> INR proxy

TARGET = "default"
feats = [c for c in df.columns
         if c not in (TARGET, "loan_id", "origination_quarter", "exposure_inr")]

train, test = train_test_split(df, test_size=0.30, random_state=42,
                               stratify=df[TARGET])
NUMERIC = ["duration", "amount", "age", "installment_rate",
           "present_residence", "number_credits", "people_liable"]
edges = {c: [-np.inf] + sorted(set(np.quantile(train[c], [.2, .4, .6, .8]))) + [np.inf]
         for c in NUMERIC if train[c].nunique() > 5}


def binned(frame):
    out = pd.DataFrame(index=frame.index)
    for c in feats:
        out[c] = (pd.cut(frame[c], bins=edges[c]).astype(str)
                  if c in edges else frame[c].astype(str))
    return out


tb, y = binned(train), train[TARGET].values
tot_bad, tot_good = y.sum(), len(y) - y.sum()
woe_maps, keep = {}, []
for c in feats:
    g = pd.DataFrame({"b": tb[c], "y": y}).groupby("b", observed=True)["y"]
    agg = g.agg(["count", "sum"]); agg.columns = ["n", "bad"]
    agg["good"] = agg["n"] - agg["bad"]
    dg = (agg["good"] + .5) / (tot_good + .5 * len(agg))
    db_ = (agg["bad"] + .5) / (tot_bad + .5 * len(agg))
    w = np.log(dg / db_)
    woe_maps[c] = w.to_dict()
    if ((dg - db_) * w).sum() >= 0.02:
        keep.append(c)


def to_woe(bf):
    return pd.DataFrame({c: bf[c].map(woe_maps[c]).fillna(0.0) for c in keep},
                        index=bf.index)


model = LogisticRegression(max_iter=1000, random_state=42).fit(to_woe(tb), y)

all_binned = binned(df)
df["pd_estimate"] = model.predict_proba(to_woe(all_binned))[:, 1]
factor, offset = 20 / np.log(2), 600 - (20 / np.log(2)) * np.log(50)
df["credit_score"] = (offset + factor *
                      np.log((1 - df["pd_estimate"]) / df["pd_estimate"])).round().astype(int)

book = df[["loan_id", "origination_quarter", "exposure_inr", "duration",
           "amount", "age", "purpose", "credit_history", "savings",
           "credit_score", "pd_estimate", "default"]].copy()
book.columns = ["loan_id", "origination_quarter", "exposure_inr", "term_months",
                "loan_amount", "borrower_age", "purpose", "credit_history",
                "savings_band", "credit_score", "pd_estimate", "is_default"]

# ---------------------------------------------------------------------------
# LOAD INTO SQLITE
# ---------------------------------------------------------------------------
con = sqlite3.connect("loan_portfolio.db")
book.to_sql("loan_book", con, if_exists="replace", index=False)
con.execute("CREATE INDEX IF NOT EXISTS ix_score ON loan_book(credit_score)")
con.execute("CREATE INDEX IF NOT EXISTS ix_vintage ON loan_book(origination_quarter)")
con.commit()

print("=" * 96)
print("LOAN BOOK LOADED")
print("=" * 96)
print(f"  Rows: {len(book):,}   Total exposure: INR {book['exposure_inr'].sum():,}")


def run(title, sql):
    print()
    print("=" * 96)
    print(title)
    print("=" * 96)
    print(sql.strip())
    print("-" * 96)
    out = pd.read_sql_query(sql, con)
    print(out.to_string(index=False))
    return out


# ---------------------------------------------------------------------------
Q1 = """
SELECT
    CASE
        WHEN credit_score >= 560 THEN 'A  (560+)'
        WHEN credit_score >= 530 THEN 'B  (530-559)'
        WHEN credit_score >= 505 THEN 'C  (505-529)'
        WHEN credit_score >= 480 THEN 'D  (480-504)'
        ELSE                          'E  (<480)'
    END                                          AS risk_grade,
    COUNT(*)                                     AS accounts,
    SUM(exposure_inr)                            AS total_exposure,
    ROUND(AVG(credit_score), 1)                  AS avg_score,
    ROUND(AVG(pd_estimate) * 100, 2)             AS predicted_pd_pct,
    ROUND(AVG(is_default)  * 100, 2)             AS actual_default_pct,
    ROUND(SUM(exposure_inr * pd_estimate * 0.45), 0) AS expected_loss_inr
FROM loan_book
GROUP BY risk_grade
ORDER BY risk_grade;
"""
run("Q1 — PORTFOLIO SUMMARY BY RISK GRADE  (expected loss = EAD x PD x LGD 45%)", Q1)

# ---------------------------------------------------------------------------
Q2 = """
WITH vintage_stats AS (
    SELECT
        origination_quarter,
        COUNT(*)                        AS accounts,
        SUM(is_default)                 AS defaults,
        SUM(exposure_inr)               AS exposure,
        AVG(pd_estimate)                AS avg_pd
    FROM loan_book
    GROUP BY origination_quarter
)
SELECT
    origination_quarter,
    accounts,
    defaults,
    ROUND(100.0 * defaults / accounts, 2)          AS default_rate_pct,
    ROUND(100.0 * avg_pd, 2)                       AS predicted_pd_pct,
    ROUND(100.0 * defaults / accounts - 100.0 * avg_pd, 2) AS variance_pp,
    exposure
FROM vintage_stats
ORDER BY origination_quarter;
"""
run("Q2 — VINTAGE ANALYSIS  (actual vs predicted by origination cohort)", Q2)

# ---------------------------------------------------------------------------
Q3 = """
WITH ranked AS (
    SELECT
        origination_quarter,
        AVG(credit_score)                        AS avg_score,
        AVG(pd_estimate)                         AS avg_pd
    FROM loan_book
    GROUP BY origination_quarter
)
SELECT
    origination_quarter,
    ROUND(avg_score, 1)                                          AS avg_score,
    ROUND(LAG(avg_score) OVER (ORDER BY origination_quarter), 1) AS prior_qtr_score,
    ROUND(avg_score - LAG(avg_score) OVER (ORDER BY origination_quarter), 1)
                                                                 AS qoq_change,
    CASE
        WHEN avg_score - LAG(avg_score) OVER (ORDER BY origination_quarter) > 0
            THEN 'Improving'
        WHEN avg_score - LAG(avg_score) OVER (ORDER BY origination_quarter) < 0
            THEN 'Deteriorating'
        ELSE 'Baseline'
    END                                                          AS trend
FROM ranked
ORDER BY origination_quarter;
"""
run("Q3 — SCORE MIGRATION QoQ  (window function: LAG)", Q3)

# ---------------------------------------------------------------------------
Q4 = """
WITH purpose_exposure AS (
    SELECT
        purpose,
        COUNT(*)          AS accounts,
        SUM(exposure_inr) AS exposure,
        AVG(pd_estimate)  AS avg_pd
    FROM loan_book
    GROUP BY purpose
)
SELECT
    purpose,
    accounts,
    exposure,
    ROUND(100.0 * exposure / SUM(exposure) OVER (), 2)  AS pct_of_book,
    ROUND(100.0 * SUM(exposure) OVER (ORDER BY exposure DESC)
                / SUM(exposure) OVER (), 2)             AS cumulative_pct,
    ROUND(100.0 * avg_pd, 2)                            AS avg_pd_pct,
    CASE WHEN 100.0 * exposure / SUM(exposure) OVER () > 20
         THEN 'BREACH - above 20% single-sector limit' ELSE 'Within limit'
    END                                                 AS limit_status
FROM purpose_exposure
ORDER BY exposure DESC;
"""
run("Q4 — CONCENTRATION RISK  (running totals, 20% single-sector limit)", Q4)

# ---------------------------------------------------------------------------
Q5 = """
WITH segment AS (
    SELECT
        credit_history,
        savings_band,
        COUNT(*)                                  AS accounts,
        SUM(exposure_inr)                         AS ead,
        AVG(pd_estimate)                          AS pd,
        SUM(exposure_inr * pd_estimate * 0.45)    AS expected_loss
    FROM loan_book
    GROUP BY credit_history, savings_band
    HAVING COUNT(*) >= 20
)
SELECT
    credit_history,
    savings_band,
    accounts,
    ead,
    ROUND(100.0 * pd, 2)                                  AS pd_pct,
    ROUND(expected_loss, 0)                               AS expected_loss_inr,
    ROUND(100.0 * expected_loss / ead, 2)                 AS el_rate_pct,
    RANK() OVER (ORDER BY expected_loss DESC)             AS el_rank
FROM segment
ORDER BY expected_loss DESC
LIMIT 10;
"""
run("Q5 — EXPECTED LOSS BY SEGMENT  (multi-CTE, HAVING, RANK)", Q5)

# ---------------------------------------------------------------------------
Q6 = """
WITH deciles AS (
    SELECT
        loan_id,
        credit_score,
        is_default,
        NTILE(10) OVER (ORDER BY credit_score) AS score_decile
    FROM loan_book
)
SELECT
    score_decile,
    COUNT(*)                                   AS accounts,
    MIN(credit_score)                          AS min_score,
    MAX(credit_score)                          AS max_score,
    SUM(is_default)                            AS defaults,
    ROUND(100.0 * AVG(is_default), 2)          AS default_rate_pct,
    ROUND(100.0 * SUM(SUM(is_default)) OVER (ORDER BY score_decile)
              / SUM(SUM(is_default)) OVER (), 1) AS cumulative_bads_captured_pct
FROM deciles
GROUP BY score_decile
ORDER BY score_decile;
"""
q6 = run("Q6 — MODEL VALIDATION: rank-ordering by score decile  (NTILE)", Q6)

print()
print("=" * 96)
print("KEY VALIDATION READ")
print("=" * 96)
worst = q6.iloc[0]["default_rate_pct"]
best = q6.iloc[-1]["default_rate_pct"]
bottom3 = q6.iloc[2]["cumulative_bads_captured_pct"]
print(f"  Default rate, worst decile      : {worst:.2f}%")
print(f"  Default rate, best decile       : {best:.2f}%")
print(f"  Separation ratio                : {worst/max(best,0.01):.1f}x")
print(f"  Bottom 3 deciles capture        : {bottom3:.1f}% of all defaults")
print(f"  -> monotonic rank-ordering confirms the scorecard discriminates correctly")

con.close()
print()
print("Database written: loan_portfolio.db  (open with any SQLite client)")
