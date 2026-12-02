# Data Purchase — single-tape analysis

Processing and first results for the single-tape order-flow experiment (branch `single-tape-nov26`, matching the platform branch of the same name).

Each round shows one tape of buy and sell orders. The tape is always informative: 20% of orders come from informed traders, and about 10 orders arrive. Participants forecast the chance the asset is worth E$100, bet on High or Low, and choose how much to bet. Treatments are between participants: the tape is free, paid for in every round (mandatory), or offered for purchase (optional), at E$20. Within participants, half of the 24 main rounds show the buy, sell and net counts next to the tape.

## Layout

```
config/
  sessions.yaml      # which raw folders and oTree session codes to keep
  parameters.yaml    # show-up fee, endowment, completion pages
data/
  raw/{session_id}/  # immutable oTree exports
  payments/          # payments_{session id}.xlsx, session_log_{session id}.yaml
  processed/         # rounds.csv, participants.csv, order_flow.csv
src/build/           # process_payments.py, process_panels.py
src/analysis/        # pilot_summary.py
output/tables/       # pilot_summary.json (regenerated, not tracked)
```

## Setup

```bash
cd datapurchase_analysis
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Adding a session

1. Create `data/raw/YYYYMMDD_Label/` and copy the oTree CSVs in, keeping their filenames. The build reads `all_apps_wide_`, `main_`, `main_custom_export_` and `PageTimes-` for that export date.
2. Register it in `config/sessions.yaml`. List only the real `session.code` values. Demo sessions in the same export are excluded both by that list and by `session.is_demo`. Record the platform commit the session ran on.
3. Do not edit files under `data/raw/`.

This branch handles sessions that run instructions, quiz and rounds (session config `pilot_play`). A session that also runs the post-experiment app needs its questionnaire merged into `participants.csv`.

## Payments and the session log

```bash
make payments ID=20261201_Pilot
```

Writes `data/payments/payments_{id}.xlsx` and `session_log_{id}.yaml`. A completer is someone whose last page is `SessionPayoff`.

The amount is the one that page showed: the wealth of the randomly selected main round plus that round's forecast bonus, in E$, times the session's exchange rate. The exchange rate is read from the session's own oTree config in the export. oTree's `participant.payoff` is 0 in these sessions and is not used, so the oTree Payments page is not a valid source.

The workbook lists the Prolific ID (`participant.label`) next to each amount. The Prolific ID appears only there and in `data/raw/`. It is left out of `data/processed/`.

## Analysis files

```bash
make panels
```

| File | Contents |
|---|---|
| `rounds.csv` | One row per completer per round, including the two practice rounds (`is_practice`). |
| `participants.csv` | One row per completer: treatment, device, payment, minutes, rounds with the tape seen and bought. |
| `order_flow.csv` | Every tape drawn for the session, one row per participant slot per round. `completer` marks the tapes behind `rounds.csv`. |

The build stops if stored payoffs do not follow the task's rules: wealth is endowment minus fee plus or minus the bet, the fee is charged exactly when the treatment says so, and the Bayesian forecast reproduces from the tape.

`rounds.csv` is the analysis sample. Main-round regressions should restrict to `is_practice == 0`. Useful columns:

- `treatment` is `free`, `mandatory`, or `optional`.
- `show_summary` is 1 when the buy, sell and net counts were shown next to the tape. In the raw export these are the rounds with `player.complexity == "low"` (platform commit `31ee622`).
- `data_revealed` is 1 when the participant saw the tape. `pay_for_data` is 1 only in the optional treatment, after a confirmed purchase. `fee_paid` is E$20 in every mandatory round, seen or not.
- `prob_high` is the forecast that the asset is worth 100, on a 0–100 scale. `bayes_prob_high` is the posterior of a Bayesian who sees the tape, on a 0–1 scale. `brier` is the squared error of the forecast.
- `bet_high` is the side of the bet and `bet_correct` whether it matched the asset. `investment_amount` is the bet in E$, and `investment_share` the bet as a percent of cash left after the fee. `signed_investment` and `signed_share` are positive for a High bet and negative for a Low bet.
- `orders` is the tape in arrival order (`B` or `S`). `imbalance` is buys minus sells. `sign_correct` is whether its sign matches the realized state; it is missing on a tie.
- `investment_payoff` is the round's wealth after the fee and the bet. `selected_for_payment` marks the round drawn for payment.
- `decision_seconds` is the time on the decision page, from the page-time export, to the second. `reveal_seconds` is the time from page load to opening the tape.

## Summary statistics and results

```bash
make summary
```

Prints the tables and saves the same numbers to `output/tables/pilot_summary.json`. Means are over main rounds. Standard errors are clustered by participant. The free-versus-mandatory contrast is the randomized one; optional buyers chose to buy, so that arm is a selected sample.

`make all ID=20261201_Pilot` runs the three steps in order.
