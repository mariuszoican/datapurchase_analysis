"""
Robustness checks for the behavioural patterns in the single-tape pilot:
tape length, the stake after a win, trends over the session, and recency.

Clustered standard errors are computed directly with numpy. statsmodels'
cluster covariance stalls on some designs with indicator variables.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_summary import PROCESSED, add_derived  # noqa: E402


def ols(data: pd.DataFrame, y: str, xs: list[str], term: str) -> str:
    """OLS with participant-clustered errors; returns the line for ``term``."""
    d = data[[y, *xs, "participant_code"]].dropna()
    X = np.column_stack([np.ones(len(d)), d[xs].to_numpy(float)])
    v = d[y].to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, v, rcond=None)
    resid = v - X @ beta
    groups = pd.factorize(d["participant_code"])[0]
    n_groups = int(groups.max()) + 1
    scores = np.zeros((n_groups, X.shape[1]))
    np.add.at(scores, groups, X * resid[:, None])
    bread = np.linalg.pinv(X.T @ X)
    adjust = n_groups / (n_groups - 1) * (len(d) - 1) / (len(d) - X.shape[1])
    cov = bread @ (scores.T @ scores) @ bread * adjust
    k = 1 + xs.index(term)
    b, se = float(beta[k]), float(np.sqrt(cov[k, k]))
    p = float(2 * stats.t.sf(abs(b / se), n_groups - 1))
    return f"{b:+.2f} (se {se:.2f}, p {p:.4f})  n {len(d)}/{n_groups}"


def within(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Remove each person's mean from the listed columns."""
    d = data.copy()
    for column in columns:
        d[column] = d[column] - d.groupby("participant_code")[column].transform("mean")
    return d


def net(orders: str) -> int:
    return orders.count("B") - orders.count("S")


def main() -> None:
    rounds = pd.read_csv(PROCESSED / "rounds.csv")
    m = add_derived(rounds.loc[~rounds["is_practice"].astype(bool)])
    m = m.sort_values(["participant_code", "main_round"]).reset_index(drop=True)
    by_person = m.groupby("participant_code")
    m["lag_win"] = by_person["bet_correct"].shift(1).astype(float)
    m["lag_amount"] = by_person["investment_amount"].shift(1)
    m["round_c"] = (m["main_round"] - 12.5) / 12
    m["summary"] = m["show_summary"].astype(float)
    m["last3"] = m["orders"].str[-3:].map(net)
    m["first3"] = m["orders"].str[:3].map(net)
    m["earlier"] = m["imbalance"] - m["last3"]
    m["third"] = pd.cut(m["main_round"], [0, 8, 16, 24], labels=["1-8", "9-16", "17-24"])
    seen = m.loc[m["data_revealed"].eq(1)].copy()

    print("A. TAPE LENGTH", flush=True)
    print("   Outcome: how far the forecast goes in the tape's direction, sign(imbalance) x (forecast - 50).")
    d = seen.loc[seen["imbalance"].ne(0)].copy()
    sign = np.sign(d["imbalance"])
    d["toward"] = sign * (d["prob_high"] - 50)
    d["bayes_toward"] = sign * (d["bayes_pct"] - 50)
    d["bet_toward"] = sign * d["signed_share"]
    d["absimb"] = d["imbalance"].abs().clip(upper=8)
    d["n_c"] = d["n_orders"] - 10
    d["proportion"] = 10 * d["absimb"] / d["n_orders"]  # net orders per 10 orders
    dummies = [f"a{k}" for k in range(2, 9)]
    for k in range(2, 9):
        d[f"a{k}"] = d["absimb"].eq(k).astype(float)
    print("   one more order on the tape, |imbalance| held fixed:  ", ols(d, "toward", [*dummies, "n_c"], "n_c"))
    print("   Bayesian forecast, same regression (must be 0):      ", ols(d, "bayes_toward", [*dummies, "n_c"], "n_c"))
    print("   bets (signed % of cash in the tape's direction):     ", ols(d, "bet_toward", [*dummies, "n_c"], "n_c"))
    print("   horse race: |imbalance|", ols(d, "toward", ["absimb", "proportion"], "absimb"))
    print("               net orders per 10 orders", ols(d, "toward", ["absimb", "proportion"], "proportion"))
    for low, high in ((1, 2), (3, 4), (5, 8)):
        x = d.loc[d["absimb"].between(low, high)]
        cut = x["n_orders"].median()
        short, long = x.loc[x["n_orders"].le(cut)], x.loc[x["n_orders"].gt(cut)]
        print(
            f"   |imbalance| {low}-{high}: tapes of {cut:.0f} orders or fewer {short['toward'].mean():+.1f} (n {len(short)}), "
            f"longer {long['toward'].mean():+.1f} (n {len(long)});  Bayesian {short['bayes_toward'].mean():+.1f} and {long['bayes_toward'].mean():+.1f}"
        )
    d["n_x_summary"] = d["n_c"] * d["summary"]
    print("   change in the length effect when counts are shown:   ", ols(d, "toward", [*dummies, "n_c", "summary", "n_x_summary"], "n_x_summary"))
    for t in ("free", "mandatory", "optional"):
        print(f"   {t:10s}", ols(d.loc[d["treatment"].eq(t)], "toward", [*dummies, "n_c"], "n_c"))

    print("\nB. STAKE AFTER A WIN (E$)", flush=True)
    lagged = seen.dropna(subset=["lag_win"])
    print("   pooled, controlling the last stake:     ", ols(lagged, "investment_amount", ["lag_win", "lag_amount"], "lag_win"))
    print("   within person:                          ", ols(within(lagged, ["investment_amount", "lag_win"]), "investment_amount", ["lag_win"], "lag_win"))
    w = within(lagged, ["investment_amount", "lag_win", "abs_imbalance", "round_c"])
    print("   within person, with |imbalance|, round: ", ols(w, "investment_amount", ["lag_win", "abs_imbalance", "round_c"], "lag_win"))
    print(
        "   mean stake after a loss E$%.1f, after a win E$%.1f"
        % (lagged.loc[lagged["lag_win"].eq(0), "investment_amount"].mean(), lagged.loc[lagged["lag_win"].eq(1), "investment_amount"].mean())
    )

    print("\nC. OVER THE SESSION (first to last round is 1.92 units)", flush=True)
    w = within(seen, ["investment_amount", "round_c", "abs_imbalance"])
    print("   stake, within person:", ols(w, "investment_amount", ["round_c", "abs_imbalance"], "round_c"))
    thirds = seen.groupby("third", observed=True)
    print("   stake by third:", thirds["investment_amount"].mean().round(1).to_dict())
    print("   bet correct by third:", thirds["bet_correct"].mean().round(3).to_dict())
    print("   bet with the tape by third:", thirds["with_tape"].mean().round(3).to_dict())
    print("   wealth before fee by third:", thirds["gross"].mean().round(1).to_dict())
    print("   median decision seconds by third:", m.groupby("third", observed=True)["decision_seconds"].median().to_dict())

    print("\nD. RECENCY (forecast points per net order)", flush=True)
    print("   last 3 orders:   ", ols(seen, "prob_high", ["last3", "earlier"], "last3"))
    print("   earlier orders:  ", ols(seen, "prob_high", ["last3", "earlier"], "earlier"))
    print("   extra weight on the last 3:  ", ols(seen, "prob_high", ["imbalance", "last3"], "last3"))
    print("   extra weight on the first 3: ", ols(seen, "prob_high", ["imbalance", "first3"], "first3"))
    print("   tape only:    ", ols(seen.loc[seen["summary"].eq(0)], "prob_high", ["imbalance", "last3"], "last3"))
    print("   counts shown: ", ols(seen.loc[seen["summary"].eq(1)], "prob_high", ["imbalance", "last3"], "last3"))
    x = seen.copy()
    x["l_s"] = x["last3"] * x["summary"]
    x["i_s"] = x["imbalance"] * x["summary"]
    print("   difference with counts: ", ols(x, "prob_high", ["imbalance", "last3", "summary", "i_s", "l_s"], "l_s"))
    print("   on bets (signed % of cash): ", ols(seen, "signed_share", ["imbalance", "last3"], "last3"))
    print("   tapes of 6 or more orders:  ", ols(seen.loc[seen["n_orders"].ge(6)], "prob_high", ["imbalance", "last3"], "last3"))
    print("   Bayesian forecast (must be 0):", ols(seen, "bayes_pct", ["imbalance", "last3"], "last3"))

    print("\nE. FORECASTS ON TIED TAPES", flush=True)
    t = seen.loc[seen["imbalance"].eq(0)]
    print(
        "   mean %.1f, median %.0f; exactly 50 in %.0f%%, below in %.0f%%, above in %.0f%% (n %d)"
        % (t["prob_high"].mean(), t["prob_high"].median(), 100 * t["prob_high"].eq(50).mean(), 100 * t["prob_high"].lt(50).mean(), 100 * t["prob_high"].gt(50).mean(), len(t))
    )
    last_sell = t["orders"].str[-1].eq("S")
    print("   last order a sell: %.1f (n %d); a buy: %.1f (n %d)" % (t.loc[last_sell, "prob_high"].mean(), last_sell.sum(), t.loc[~last_sell, "prob_high"].mean(), (~last_sell).sum()))
    print("   bets on tied tapes: High in %.0f%%" % (100 * t["bet_high"].mean()))
    print("   all seen rounds: mean forecast %.1f, Bayesian %.1f, asset High in %.1f%%" % (seen["prob_high"].mean(), seen["bayes_pct"].mean(), 100 * seen["outcome_high"].mean()))


if __name__ == "__main__":
    main()
