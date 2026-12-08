# Credit Risk Scorecard — Probability of Default Model

A retail credit scorecard built end-to-end: Weight of Evidence binning, logistic regression, points-based score scaling, and a SQL portfolio-analytics layer.

**Tech:** Python (pandas, NumPy, scikit-learn) · SQL (SQLite) · Statistical validation

---

## What this does

Banks and NBFCs decide who to lend to using a *scorecard* — a model that turns an applicant's attributes into a single score, which maps to a probability of default. This project builds one the way credit risk teams actually build them, following the Siddiqi scorecard framework:

1. **Coarse-classing** — every attribute grouped into bins
2. **Weight of Evidence (WOE)** transformation of each bin
3. **Information Value (IV)** for feature selection
4. **Logistic regression** on WOE-transformed features
5. **Points-based scaling** of log-odds using the PDO method
6. **Validation** — AUC, Gini, KS statistic, decile rank-ordering
7. **Portfolio analytics in SQL** — vintage analysis, concentration limits, expected loss

Logistic regression is used deliberately rather than a gradient-boosted or neural model: credit decisions must be explainable to both the customer and the regulator, so interpretability outranks a marginal accuracy gain.

---

## Results

### Model performance

| Metric | Train | Test |
|---|---|---|
| AUC | 0.8238 | **0.8000** |
| Gini | 0.6475 | **0.6000** |
| KS statistic | 0.5231 | **0.5190** |

Train-test AUC gap of 0.024 — the model generalises without overfitting.

### Feature selection

20 attributes screened, 16 retained at IV ≥ 0.02. Strongest predictors:

| Feature | Information Value | Strength |
|---|---|---|
| Checking account status | 0.630 | Very strong |
| Credit history | 0.252 | Medium |
| Savings | 0.221 | Medium |
| Loan duration | 0.184 | Medium |

### Rank-ordering (test set)

The core validation check — default rates must increase monotonically as score falls:

| Grade | Accounts | Actual default rate | Predicted PD |
|---|---|---|---|
| A (best) | 60 | 6.7% | 5.0% |
| B | 57 | 14.0% | 12.1% |
| C | 59 | 17.0% | 23.1% |
| D | 64 | 43.8% | 40.8% |
| E (worst) | 60 | 66.7% | 66.3% |

### Cut-off analysis

| Policy | Approval rate | Portfolio bad rate | Defaults avoided |
|---|---|---|---|
| Approve all | 100% | 30.0% | 0 |
| Decline bottom 20% | 80.0% | 20.8% | 40 |
| Decline bottom 30% | 70.7% | 17.0% | 54 |
| Decline bottom 50% | 50.0% | 10.7% | 74 |

Declining the weakest 30% of applications cuts the portfolio bad rate from 30% to 17%.

---

## SQL analytics layer

`sql_portfolio_analytics.py` loads the scored book into SQLite and runs six portfolio-monitoring queries:

| Query | Technique | Purpose |
|---|---|---|
| Q1 | CASE, aggregation | Portfolio summary and expected loss by risk grade |
| Q2 | CTE, GROUP BY | Vintage analysis — actual vs predicted by cohort |
| Q3 | Window function (LAG) | Quarter-on-quarter score migration |
| Q4 | Running totals (SUM OVER) | Concentration risk vs a 20% single-sector limit |
| Q5 | Multi-CTE, HAVING, RANK | Expected loss ranked by segment |
| Q6 | NTILE(10) | Decile rank-ordering validation |

Expected loss uses the Basel formulation: **EL = PD × LGD × EAD** (LGD assumed 45%, the Foundation IRB benchmark for unsecured retail).

Q6 output shows clean monotonic separation across all ten deciles — 74.0% default rate in the worst decile against 2.0% in the best, with the bottom three deciles capturing 60.3% of all defaults. *(Note: Q6 runs across the full book including training rows, so it is in-sample. The out-of-sample figure is the 0.80 test AUC above.)*

---

## Data

**Statlog (German Credit)** — 1,000 loan applications, 20 attributes, 30% default rate. Public benchmark dataset from the UCI Machine Learning Repository, widely used as the standard reference set for credit scoring.

Origination quarters and INR exposure values in the SQL layer are labelled synthetic fields added to give the vintage and concentration queries a time and exposure axis; the underlying credit attributes and default outcomes are the real dataset.

---

## Running it

```bash
pip install pandas numpy scikit-learn
python3 build_scorecard.py            # model, validation, scorecard
python3 sql_portfolio_analytics.py    # SQL portfolio analytics
```

## Files

| File | Contents |
|---|---|
| `build_scorecard.py` | WOE/IV binning, logistic regression, scorecard scaling, validation |
| `sql_portfolio_analytics.py` | SQLite load and six analytical queries |
| `german_credit.csv` | Source dataset |
| `loan_portfolio.db` | Scored loan book — open in any SQLite client |
| `output_scorecard.csv` | Points table by attribute bin |
| `output_iv_table.csv` | Information Value ranking |
| `output_risk_grades.csv` | Grade-level performance |
| `RESULTS.txt` / `RESULTS_SQL.txt` | Full console output |
