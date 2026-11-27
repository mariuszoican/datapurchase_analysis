# Data Purchase — binomial-asset analysis

Processing for the binomial-asset order-flow experiment (branch `binomialasset-nov26`).

## Layout

```
config/
  sessions.yaml      # which raw folders and oTree session codes to keep
  parameters.yaml    # exchange rate, show-up fee, endowment, completion pages
data/
  raw/{session_id}/  # immutable oTree exports
  payments/          # payments_{session id}.xlsx
  processed/         # rounds.csv, participants.csv, order_flow.csv
src/build/           # process_payments.py, process_panels.py
```

## Setup

```bash
cd datapurchase_analysis
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Adding a session

1. Create `data/raw/YYYYMMDD/` and copy the oTree CSVs in, keeping their filenames. The build reads `main_`, `post_exp_`, and `main_custom_export_` for that export date.
2. Register it in `config/sessions.yaml`. List only the real `session.code` values. Demo sessions in the same export are excluded both by that list and by `session.is_demo`.
3. Do not edit files under `data/raw/`.

## Payments

```bash
make payments ID=20261127_Pilot
```

Writes `data/payments/payments_{id}.xlsx` and `session_log_{id}.yaml`. A completer is someone whose last page is `Payoff` or `FinalForProlific`. Experimental payoff is `participant.payoff` in E$ times `exchange_rate` in `config/parameters.yaml`. The show-up fee is `participation_fee` in the same file (0 until you set it). Rows are kept even when email and student ID were not collected.

## Analysis files

```bash
make panels
```

| File | Contents |
|---|---|
| `rounds.csv` | One row per completer per round, including the two practice rounds (`is_practice`). |
| `participants.csv` | One row per completer: treatment, CRT score and overconfidence, Holt-Laury switch point, demographics, payoff. |
| `order_flow.csv` | The market series behind the rounds, one row per period, from the oTree custom export. |

`rounds.csv` is the analysis sample. Main-round regressions should restrict to `is_practice == 0`. Useful columns:

- `treatment` is `free`, `mandatory`, or `optional`. `complexity_high` is 1 when the round showed raw order columns.
- `informed` is the true regime. `data_revealed` is 1 when the participant opened the order flow. `pay_for_data` is 1 only in the optional treatment, after a confirmed purchase.
- `belief_informative` is the participant's regime call, and `belief_correct` compares it with `informed`. Both are missing when the order flow was not revealed.
- `prob_high` is the forecast that the asset is worth 100, on a 0–100 scale. `brier` is the squared error of that forecast. `bayes_prob_high` and `bayes_prob_informed` are the posteriors of a Bayesian who sees the whole screen.
- `investment_share` is the investment as a percent of cash left after the data fee. `selected_for_payment` marks the round that was drawn for payment.
- `imbalance` is buys minus sells in the current period. `sign_correct` is whether that sign matches the realized state; it is missing on a tie.

Overconfidence in `participants.csv` is the predicted CRT score minus the realized score.
