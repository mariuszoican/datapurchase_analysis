"""
Summary statistics and first results for the single-tape experiment.

Reads data/processed/{rounds,participants,order_flow}.csv and the session
logs, prints the tables, and saves the same numbers to
output/tables/pilot_summary.json.

Conventions
- Main rounds only (practice dropped), completers only.
- "Saw the tape" means data_revealed == 1. In the optional treatment that is
  the same as having bought it.
- Means are over rounds. Standard errors are clustered by participant, with
  t-based inference on (clusters - 1) degrees of freedom.
- Slopes are per order of imbalance (buys minus sells) unless stated.
- The free-versus-mandatory contrast is the randomized one. Optional buyers
  chose to buy, so that arm is a selected sample.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yaml
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = REPO_ROOT / "data" / "processed"
PAYMENTS = REPO_ROOT / "data" / "payments"
OUT_DIR = REPO_ROOT / "output" / "tables"

TREATMENTS = ["free", "mandatory", "optional"]
ENDOWMENT = 100.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def cluster_ols(data: pd.DataFrame, y: str, xs: list[str]):
    d = data[[y, *xs, "participant_code"]].dropna()
    if xs:
        X = sm.add_constant(d[xs].astype(float), has_constant="add")
    else:
        X = pd.DataFrame({"const": np.ones(len(d))}, index=d.index)
    groups = pd.factorize(d["participant_code"])[0]
    fit = sm.OLS(d[y].astype(float), X).fit(
        cov_type="cluster", cov_kwds={"groups": groups}, use_t=True
    )
    return fit, len(d), int(d["participant_code"].nunique())


def coef(fit, name: str) -> dict:
    low, high = fit.conf_int().loc[name]
    return {
        "b": float(fit.params[name]),
        "se": float(fit.bse[name]),
        "p": float(fit.pvalues[name]),
        "ci_low": float(low),
        "ci_high": float(high),
    }


def slope(data: pd.DataFrame, y: str, x: str) -> dict:
    fit, n, g = cluster_ols(data, y, [x])
    return {**coef(fit, x), "intercept": float(fit.params["const"]), "n": n, "people": g}


def cmean(data: pd.DataFrame, column: str) -> dict | None:
    """Mean over rounds with a participant-clustered interval."""
    d = data[[column, "participant_code"]].dropna()
    if d.empty:
        return None
    people = int(d["participant_code"].nunique())
    if people < 3:
        return {"mean": float(d[column].mean()), "se": None, "n": int(len(d)), "people": people}
    fit, n, g = cluster_ols(d, column, [])
    c = coef(fit, "const")
    return {"mean": c["b"], "se": c["se"], "ci_low": c["ci_low"], "ci_high": c["ci_high"], "n": n, "people": g}


def vs_free(data: pd.DataFrame, y: str) -> dict:
    """Differences in the mean of y from the free treatment."""
    d = data.copy()
    d["mandatory"] = d["treatment"].eq("mandatory").astype(float)
    d["optional"] = d["treatment"].eq("optional").astype(float)
    fit, n, g = cluster_ols(d, y, ["mandatory", "optional"])
    return {"mandatory": coef(fit, "mandatory"), "optional": coef(fit, "optional"), "n": n, "people": g}


def slope_vs_free(data: pd.DataFrame, y: str, x: str) -> dict:
    """Differences in the slope of y on x from the free treatment."""
    d = data.copy()
    d["mandatory"] = d["treatment"].eq("mandatory").astype(float)
    d["optional"] = d["treatment"].eq("optional").astype(float)
    d["x_mandatory"] = d[x] * d["mandatory"]
    d["x_optional"] = d[x] * d["optional"]
    fit, n, g = cluster_ols(d, y, [x, "mandatory", "optional", "x_mandatory", "x_optional"])
    return {"mandatory": coef(fit, "x_mandatory"), "optional": coef(fit, "x_optional"), "n": n, "people": g}


def welch(a: pd.Series, b: pd.Series) -> dict:
    a, b = a.dropna().astype(float), b.dropna().astype(float)
    test = stats.ttest_ind(a, b, equal_var=False)
    return {"diff": float(a.mean() - b.mean()), "t": float(test.statistic), "p": float(test.pvalue)}


def paired(data: pd.DataFrame, column: str, by: str) -> dict:
    """Within-person contrast: each person's mean where ``by`` is 1 minus
    their mean where it is 0, tested across people."""
    wide = data.groupby(["participant_code", by])[column].mean().unstack(by).dropna()
    diff = wide[1] - wide[0]
    test = stats.ttest_1samp(diff, 0.0)
    return {
        "with": float(wide[1].mean()),
        "without": float(wide[0].mean()),
        "diff": float(diff.mean()),
        "se": float(diff.std(ddof=1) / math.sqrt(len(diff))),
        "p": float(test.pvalue),
        "people": int(len(diff)),
    }


def success_prob(lam: float, alpha: float) -> float:
    """Chance that betting with the tape is right, ties broken by a coin."""
    p_buy = (1 + alpha) / 2
    total = 0.0
    for n in range(0, 80):
        p_n = math.exp(-lam) * lam**n / math.factorial(n)
        for b in range(0, n + 1):
            p_b = math.comb(n, b) * p_buy**b * (1 - p_buy) ** (n - b)
            s = n - b
            total += p_n * p_b * (1.0 if b > s else 0.5 if b == s else 0.0)
    return total


def add_derived(main: pd.DataFrame) -> pd.DataFrame:
    d = main.copy()
    sign = np.sign(d["imbalance"])
    side = 2 * d["bet_high"] - 1
    d["bayes_pct"] = 100 * d["bayes_prob_high"]
    d["gap_to_bayes"] = (d["prob_high"] - d["bayes_pct"]).abs()
    d["extremity"] = (d["prob_high"] - 50).abs()
    d["bayes_extremity"] = (d["bayes_pct"] - 50).abs()
    d["bayes_brier"] = (d["bayes_prob_high"] - d["outcome_high"]) ** 2
    d["forecast_centered"] = d["prob_high"] - 50
    d["abs_imbalance"] = d["imbalance"].abs()
    # Missing on a tied tape, where there is no side to follow.
    d["with_tape"] = np.where(sign.eq(0), np.nan, (side == sign).astype(float))
    d["right_side"] = np.where(
        sign.eq(0) | d["prob_high"].eq(50), np.nan, (np.sign(d["prob_high"] - 50) == sign).astype(float)
    )
    d["with_forecast"] = np.where(
        d["prob_high"].eq(50), np.nan, (side == np.sign(d["prob_high"] - 50)).astype(float)
    )
    d["all_in"] = d["investment_share"].ge(99.999).astype(float)
    d["zero_bet"] = d["investment_amount"].eq(0).astype(float)
    d["gross"] = d["investment_payoff"] + d["fee_paid"]
    return d


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def sample(people: pd.DataFrame, main: pd.DataFrame, logs: list[dict]) -> dict:
    started = {t: sum(log["treatments"]["started"].get(t, 0) for log in logs) for t in TREATMENTS}
    completed = {t: sum(log["treatments"]["completed"].get(t, 0) for log in logs) for t in TREATMENTS}
    table = [[completed[t], started[t] - completed[t]] for t in TREATMENTS]
    pair = stats.fisher_exact([table[0], table[2]])
    stopped = {}
    for log in logs:
        for treatment, stages in log.get("stopped_at_by_treatment", {}).items():
            for stage, n in stages.items():
                stopped.setdefault(stage, {t: 0 for t in TREATMENTS})[treatment] += n
    return {
        "slots": sum(log["counts"]["slots_in_export"] for log in logs),
        "started": sum(log["counts"]["started"] for log in logs),
        "completers": int(len(people)),
        "started_by_treatment": started,
        "completed_by_treatment": completed,
        "stopped_at": stopped,
        "completion_free_vs_optional_p": float(pair.pvalue),
        "main_rounds": int(len(main)),
        "minutes_median": float(people["minutes_total"].median()),
        "minutes_p25": float(people["minutes_total"].quantile(0.25)),
        "minutes_p75": float(people["minutes_total"].quantile(0.75)),
        "payoff_cad_mean": float(people["payoff_cad"].mean()),
        "payoff_cad_min": float(people["payoff_cad"].min()),
        "payoff_cad_max": float(people["payoff_cad"].max()),
        "payoff_cad_sum": float(people["payoff_cad"].sum()),
        "decision_seconds_median": float(main["decision_seconds"].median()),
        "devices": people["device"].value_counts().to_dict(),
    }


def tapes(main: pd.DataFrame, flow: pd.DataFrame) -> dict:
    lam = float(main["arrival_rate"].iloc[0])
    alpha = float(main["alpha"].iloc[0])

    def describe(frame: pd.DataFrame) -> dict:
        imbalance = frame["n_buys"] - frame["n_sells"]
        high = frame["asset_value"].eq(100)
        right = np.where(imbalance.eq(0), 0.5, (imbalance.gt(0) == high).astype(float))
        return {
            "tapes": int(len(frame)),
            "orders_mean": float((frame["n_buys"] + frame["n_sells"]).mean()),
            "share_high": float(high.mean()),
            "abs_imbalance_mean": float(imbalance.abs().mean()),
            "imbalance_sd": float(imbalance.std(ddof=1)),
            "share_tie": float(imbalance.eq(0).mean()),
            "tape_points_right": float(right.mean()),
        }

    counts = main["imbalance"].clip(-8, 8).value_counts().sort_index()
    return {
        "lambda": lam,
        "alpha": alpha,
        "theory_success": success_prob(lam, alpha),
        "seen_by_completers": describe(main),
        "all_drawn": describe(flow.loc[flow["practice"].eq(0)]),
        "imbalance_counts": [{"imbalance": int(i), "tapes": int(n)} for i, n in counts.items()],
    }


def access(main: pd.DataFrame) -> dict:
    out = {}
    for t in TREATMENTS:
        d = main.loc[main["treatment"].eq(t)]
        rate = d.groupby("participant_code")["data_revealed"].mean()
        out[t] = {
            "rate": float(d["data_revealed"].mean()),
            "rounds": int(len(d)),
            "people": int(len(rate)),
            "always": int(rate.eq(1).sum()),
            "never": int(rate.eq(0).sum()),
            "person_rates": sorted(round(float(v), 3) for v in rate),
        }
    out["mandatory_vs_free"] = vs_free(main.loc[main["treatment"].ne("optional")], "data_revealed")["mandatory"]

    opt = main.loc[main["treatment"].eq("optional")].sort_values(["participant_code", "main_round"]).copy()
    opt["block"] = pd.cut(opt["main_round"], [0, 8, 16, 24], labels=["1-8", "9-16", "17-24"])
    opt["lag_buy"] = opt.groupby("participant_code")["pay_for_data"].shift(1)
    opt["lag_win"] = opt.groupby("participant_code")["bet_correct"].shift(1)
    lagged = opt.dropna(subset=["lag_buy"])
    fit, n, g = cluster_ols(lagged, "pay_for_data", ["lag_buy", "lag_win"])
    out["optional_detail"] = {
        "by_block": {str(k): float(v) for k, v in opt.groupby("block", observed=True)["pay_for_data"].mean().items()},
        "after_buy": float(lagged.loc[lagged["lag_buy"].eq(1), "pay_for_data"].mean()),
        "after_no_buy": float(lagged.loc[lagged["lag_buy"].eq(0), "pay_for_data"].mean()),
        "lag_buy": coef(fit, "lag_buy"),
        "lag_win": coef(fit, "lag_win"),
        "n": n,
        "people": g,
    }
    return out


def forecasts(main: pd.DataFrame) -> dict:
    seen = main.loc[main["data_revealed"].eq(1)].copy()
    blind = main.loc[main["data_revealed"].eq(0)].copy()

    out = {"by_treatment": {}, "no_tape": {}}
    for t in TREATMENTS:
        d = seen.loc[seen["treatment"].eq(t)]
        out["by_treatment"][t] = {
            "slope": slope(d, "prob_high", "imbalance"),
            "bayes_slope": slope(d, "bayes_pct", "imbalance"),
            "on_posterior": slope(d, "prob_high", "bayes_pct"),
            "gap_to_bayes": cmean(d, "gap_to_bayes"),
            "extremity": cmean(d, "extremity"),
            "bayes_extremity": float(d["bayes_extremity"].mean()),
            "right_side": cmean(d, "right_side"),
            "brier": float(d["brier"].mean()),
            "bayes_brier": float(d["bayes_brier"].mean()),
        }
        b = blind.loc[blind["treatment"].eq(t)]
        if len(b):
            out["no_tape"][t] = {
                "rounds": int(len(b)),
                "people": int(b["participant_code"].nunique()),
                "mean_forecast": float(b["prob_high"].mean()),
                "share_at_50": float(b["prob_high"].eq(50).mean()),
                "abs_from_50": float(b["extremity"].mean()),
            }

    out["slope_vs_free"] = slope_vs_free(seen, "prob_high", "imbalance")
    out["on_posterior_vs_free"] = slope_vs_free(seen, "prob_high", "bayes_pct")
    out["gap_vs_free"] = vs_free(seen, "gap_to_bayes")
    out["right_side_vs_free"] = vs_free(seen, "right_side")

    # Intent to treat: every main round of free and mandatory, seen or not.
    itt = main.loc[main["treatment"].ne("optional")]
    out["itt_mandatory"] = slope_vs_free(itt, "prob_high", "imbalance")["mandatory"]

    # Sample size for the randomized contrast. Rough: scales this pilot's
    # standard error by 1/sqrt(n) and asks for 80% power at the 5% level.
    se = out["slope_vs_free"]["mandatory"]["se"]
    per_arm = main.loc[main["treatment"].ne("optional")].groupby("treatment")["participant_code"].nunique().mean()
    target = 1.0  # pp per order
    out["power"] = {
        "se_now": se,
        "per_arm_now": float(per_arm),
        "detectable_now": 2.8 * se,
        "target_effect": target,
        "per_arm_needed": float(per_arm * (2.8 * se / target) ** 2),
    }

    # Person-level slopes, for people who saw at least eight tapes.
    rows = []
    for code, d in seen.groupby("participant_code"):
        if len(d) >= 8 and d["imbalance"].nunique() >= 3:
            b = np.polyfit(d["imbalance"].astype(float), d["prob_high"].astype(float), 1)[0]
            rows.append({"treatment": d["treatment"].iloc[0], "slope": float(b)})
    persons = pd.DataFrame(rows)
    out["person_slopes"] = {}
    for t in TREATMENTS:
        s = persons.loc[persons["treatment"].eq(t), "slope"]
        out["person_slopes"][t] = {
            "people": int(len(s)),
            "mean": float(s.mean()),
            "median": float(s.median()),
            "negative": int(s.lt(0).sum()),
            "values": sorted(round(float(v), 2) for v in s),
        }
    free = persons.loc[persons["treatment"].eq("free"), "slope"]
    out["person_slopes"]["mandatory_vs_free"] = welch(persons.loc[persons["treatment"].eq("mandatory"), "slope"], free)
    out["person_slopes"]["optional_vs_free"] = welch(persons.loc[persons["treatment"].eq("optional"), "slope"], free)

    # Mean forecast at each imbalance, for the chart.
    seen["imb_bin"] = seen["imbalance"].clip(-6, 6)
    curve = seen.groupby(["imb_bin", "treatment"])["prob_high"].mean().unstack("treatment").reindex(columns=TREATMENTS)
    curve["bayes"] = seen.groupby("imb_bin")["bayes_pct"].mean()
    curve["rounds"] = seen.groupby("imb_bin").size()
    out["curve"] = [
        {"imbalance": int(i), **{k: (None if pd.isna(v) else round(float(v), 1)) for k, v in row.items()}}
        for i, row in curve.iterrows()
    ]
    return out


def bets(main: pd.DataFrame) -> dict:
    seen = main.loc[main["data_revealed"].eq(1)].copy()
    blind = main.loc[main["data_revealed"].eq(0)].copy()

    out = {"by_treatment": {}, "no_tape": {}}
    for t in TREATMENTS:
        d = seen.loc[seen["treatment"].eq(t)]
        out["by_treatment"][t] = {
            "with_tape": cmean(d, "with_tape"),
            "with_forecast": cmean(d, "with_forecast"),
            "share_of_cash": cmean(d, "investment_share"),
            "amount": cmean(d, "investment_amount"),
            "all_in": float(d["all_in"].mean()),
            "zero_bet": float(d["zero_bet"].mean()),
            "bet_correct": cmean(d, "bet_correct"),
            "amount_on_abs_imbalance": slope(d, "investment_amount", "abs_imbalance"),
            "signed_on_imbalance": slope(d, "signed_share", "imbalance"),
            "pass_through": slope(d, "signed_share", "forecast_centered"),
        }
        b = blind.loc[blind["treatment"].eq(t)]
        if len(b):
            out["no_tape"][t] = {
                "rounds": int(len(b)),
                "people": int(b["participant_code"].nunique()),
                "bet_high": float(b["bet_high"].mean()),
                "amount": float(b["investment_amount"].mean()),
                "share_of_cash": float(b["investment_share"].mean()),
                "zero_bet": float(b["zero_bet"].mean()),
                "bet_correct": float(b["bet_correct"].mean()),
            }

    out["pass_through_vs_free"] = slope_vs_free(seen, "signed_share", "forecast_centered")
    out["signed_slope_vs_free"] = slope_vs_free(seen, "signed_share", "imbalance")
    for column in ("with_tape", "bet_correct", "investment_amount", "investment_share", "all_in"):
        out[f"{column}_vs_free"] = vs_free(seen, column)

    seen["imb_bin"] = seen["imbalance"].clip(-6, 6)
    curve = seen.groupby(["imb_bin", "treatment"])["signed_share"].mean().unstack("treatment").reindex(columns=TREATMENTS)
    out["curve"] = [
        {"imbalance": int(i), **{k: (None if pd.isna(v) else round(float(v), 1)) for k, v in row.items()}}
        for i, row in curve.iterrows()
    ]
    return out


def summary_effect(main: pd.DataFrame) -> dict:
    """Counts shown next to the tape versus the tape alone, within person."""
    seen = main.loc[main["data_revealed"].eq(1)].copy()
    seen["summary"] = seen["show_summary"].astype(float)
    seen["imb_x_summary"] = seen["imbalance"] * seen["summary"]
    fit, n, g = cluster_ols(seen, "prob_high", ["imbalance", "summary", "imb_x_summary"])
    fit_bet, _, _ = cluster_ols(seen, "signed_share", ["imbalance", "summary", "imb_x_summary"])

    # The same contrast person by person: each person's slope with the counts
    # minus their slope without, for people with enough rounds of both kinds.
    diffs = []
    for _, d in seen.groupby("participant_code"):
        a, b = d.loc[d["show_summary"].eq(1)], d.loc[d["show_summary"].eq(0)]
        if min(len(a), len(b)) >= 6 and min(a["imbalance"].nunique(), b["imbalance"].nunique()) >= 3:
            sa = np.polyfit(a["imbalance"].astype(float), a["prob_high"].astype(float), 1)[0]
            sb = np.polyfit(b["imbalance"].astype(float), b["prob_high"].astype(float), 1)[0]
            diffs.append(sa - sb)
    diffs = pd.Series(diffs)
    test = stats.ttest_1samp(diffs, 0.0)

    by_treatment = {}
    for t in TREATMENTS:
        d = seen.loc[seen["treatment"].eq(t)]
        f, n_t, g_t = cluster_ols(d, "prob_high", ["imbalance", "summary", "imb_x_summary"])
        by_treatment[t] = {
            "tape_only": coef(f, "imbalance"),
            "extra_with_counts": coef(f, "imb_x_summary"),
            "n": n_t,
            "people": g_t,
        }

    return {
        "forecast_slope": {
            "tape_only": coef(fit, "imbalance"),
            "extra_with_counts": coef(fit, "imb_x_summary"),
            "n": n,
            "people": g,
        },
        "forecast_slope_within_person": {
            "diff": float(diffs.mean()),
            "se": float(diffs.std(ddof=1) / math.sqrt(len(diffs))),
            "p": float(test.pvalue),
            "people": int(len(diffs)),
            "share_positive": float(diffs.gt(0).mean()),
        },
        "forecast_slope_by_treatment": by_treatment,
        "bet_slope": {"tape_only": coef(fit_bet, "imbalance"), "extra_with_counts": coef(fit_bet, "imb_x_summary")},
        "gap_to_bayes": paired(seen, "gap_to_bayes", "show_summary"),
        "right_side": paired(seen, "right_side", "show_summary"),
        "with_tape": paired(seen, "with_tape", "show_summary"),
        "amount": paired(seen, "investment_amount", "show_summary"),
        "bet_correct": paired(seen, "bet_correct", "show_summary"),
        "wealth": paired(seen, "gross", "show_summary"),
        "decision_seconds": paired(seen, "decision_seconds", "show_summary"),
        "reveal_rate": paired(main, "data_revealed", "show_summary"),
    }


def earnings(main: pd.DataFrame, pi: float) -> dict:
    out = {"by_treatment": {}, "by_tape": {}}
    for t in TREATMENTS:
        x = main.loc[main["treatment"].eq(t)]
        out["by_treatment"][t] = {
            "wealth": cmean(x, "investment_payoff"),
            "gross": cmean(x, "gross"),
            "fee": float(x["fee_paid"].mean()),
            "bet_correct": float(x["bet_correct"].mean()),
        }
        for seen_flag, label in ((1, "saw"), (0, "did_not_see")):
            y = x.loc[x["data_revealed"].eq(seen_flag)]
            if len(y):
                out["by_tape"][f"{t}_{label}"] = {
                    "rounds": int(len(y)),
                    "people": int(y["participant_code"].nunique()),
                    "wealth": float(y["investment_payoff"].mean()),
                    "gross": float(y["gross"].mean()),
                    "bet_correct": float(y["bet_correct"].mean()),
                    "with_tape": None if label != "saw" else float(y["with_tape"].mean()),
                    "share_of_cash": float(y["investment_share"].mean()),
                    "amount": float(y["investment_amount"].mean()),
                }
    out["wealth_vs_free"] = vs_free(main, "investment_payoff")
    out["gross_vs_free"] = vs_free(main, "gross")
    fee = float(main.loc[main["fee_paid"].gt(0), "fee_paid"].iloc[0])
    edge = 2 * pi - 1  # expected gain per E$1 bet with the tape
    out["benchmarks"] = {
        "fee": fee,
        "edge_per_dollar": edge,
        "no_tape": ENDOWMENT,
        "free_all_in": ENDOWMENT * (1 + edge),
        "paid_all_in": (ENDOWMENT - fee) * (1 + edge),
        "break_even_bet": fee / edge,
        "break_even_share_of_cash": 100 * fee / edge / (ENDOWMENT - fee),
    }
    return out


def timing(main: pd.DataFrame) -> dict:
    out = {}
    for t in TREATMENTS:
        d = main.loc[main["treatment"].eq(t)]
        saw = d.loc[d["data_revealed"].eq(1)]
        blind = d.loc[d["data_revealed"].eq(0)]
        out[t] = {
            "saw_median": float(saw["decision_seconds"].median()),
            "did_not_see_median": float(blind["decision_seconds"].median()) if len(blind) else None,
            "reveal_seconds_median": float(saw["reveal_seconds"].median()),
        }
    return out


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------


def _b(c: dict, digits: int = 2) -> str:
    return f"{c['b']:+.{digits}f} (se {c['se']:.{digits}f}, p {c['p']:.3f})"


def _m(c: dict | None, digits: int = 1, scale: float = 1.0) -> str:
    if c is None:
        return "n/a"
    if c.get("se") is None:
        return f"{scale * c['mean']:.{digits}f}"
    return f"{scale * c['mean']:.{digits}f} [{scale * c['ci_low']:.{digits}f}, {scale * c['ci_high']:.{digits}f}]"


def _p(x: dict) -> str:
    return f"with {x['with']:.2f}  without {x['without']:.2f}  diff {x['diff']:+.2f} (se {x['se']:.2f}, p {x['p']:.3f}, {x['people']} people)"


def report(r: dict) -> None:
    s, t, a, f, b, k, e, tm = (
        r[key] for key in ("sample", "tapes", "access", "forecasts", "bets", "summary", "earnings", "timing")
    )
    print("\nSAMPLE")
    print(f"  slots {s['slots']}  started {s['started']}  completed {s['completers']}  main rounds {s['main_rounds']}")
    print(f"  started   {s['started_by_treatment']}")
    print(f"  completed {s['completed_by_treatment']}   (free vs optional completion, Fisher p {s['completion_free_vs_optional_p']:.3f})")
    print(f"  stopped at {s['stopped_at']}")
    print(f"  minutes: median {s['minutes_median']:.0f} (IQR {s['minutes_p25']:.0f} to {s['minutes_p75']:.0f}); median decision {s['decision_seconds_median']:.0f}s; devices {s['devices']}")
    print(f"  payment CAD: mean {s['payoff_cad_mean']:.2f}, range {s['payoff_cad_min']:.2f} to {s['payoff_cad_max']:.2f}, total {s['payoff_cad_sum']:.2f}")

    print("\nTAPES")
    print(f"  lambda {t['lambda']:.0f}, alpha {t['alpha']}: betting with the tape is right {100 * t['theory_success']:.1f}% of the time in theory")
    for label in ("seen_by_completers", "all_drawn"):
        x = t[label]
        print(
            f"  {label:19s} n {x['tapes']:5d}  orders {x['orders_mean']:.2f}  high {100 * x['share_high']:.1f}%  "
            f"|imb| {x['abs_imbalance_mean']:.2f}  sd {x['imbalance_sd']:.2f}  ties {100 * x['share_tie']:.1f}%  tape right {100 * x['tape_points_right']:.1f}%"
        )

    print("\nDATA ACCESS (share of main rounds in which the tape was seen)")
    for name in TREATMENTS:
        x = a[name]
        print(f"  {name:10s} {100 * x['rate']:.1f}%   always {x['always']}/{x['people']}  never {x['never']}/{x['people']}   person rates {x['person_rates']}")
    print(f"  mandatory - free: {_b(a['mandatory_vs_free'], 3)}")
    o = a["optional_detail"]
    print(f"  optional by block: { {k2: round(100 * v, 1) for k2, v in o['by_block'].items()} }")
    print(f"  optional after a purchase {100 * o['after_buy']:.1f}%, after none {100 * o['after_no_buy']:.1f}%;  lag buy {_b(o['lag_buy'])}, lag win {_b(o['lag_win'])}")

    print("\nFORECASTS, rounds with the tape seen (pp per order of imbalance)")
    for name in TREATMENTS:
        x = f["by_treatment"][name]
        print(
            f"  {name:10s} slope {_b(x['slope'])}  n {x['slope']['n']} / {x['slope']['people']} people   Bayes slope {x['bayes_slope']['b']:.2f}   "
            f"on posterior {x['on_posterior']['b']:.2f} (se {x['on_posterior']['se']:.2f})"
        )
        print(
            f"             |forecast - Bayes| {_m(x['gap_to_bayes'])}  |forecast - 50| {_m(x['extremity'])} (Bayes {x['bayes_extremity']:.1f})  "
            f"right side {_m(x['right_side'], 1, 100)}%  Brier {x['brier']:.3f} (Bayes {x['bayes_brier']:.3f})"
        )
    v = f["slope_vs_free"]
    print(f"  slope vs free:        mandatory {_b(v['mandatory'])}; optional {_b(v['optional'])}")
    v = f["on_posterior_vs_free"]
    print(f"  on posterior vs free: mandatory {_b(v['mandatory'])}; optional {_b(v['optional'])}")
    print(f"  |forecast - Bayes| vs free: mandatory {_b(f['gap_vs_free']['mandatory'])}; optional {_b(f['gap_vs_free']['optional'])}")
    print(f"  right side vs free:   mandatory {_b(f['right_side_vs_free']['mandatory'], 3)}; optional {_b(f['right_side_vs_free']['optional'], 3)}")
    print(f"  intent to treat, mandatory vs free (all rounds): {_b(f['itt_mandatory'])}")
    pw = f["power"]
    print(
        f"  power: se {pw['se_now']:.2f} with {pw['per_arm_now']:.0f} per arm detects {pw['detectable_now']:.1f} pp per order; "
        f"{pw['target_effect']:.0f} pp per order needs about {pw['per_arm_needed']:.0f} per arm"
    )
    for name in TREATMENTS:
        x = f["person_slopes"][name]
        print(f"  person slopes {name:10s} mean {x['mean']:.2f}  median {x['median']:.2f}  negative {x['negative']}/{x['people']}")
    print(f"  person slopes, mandatory - free: {f['person_slopes']['mandatory_vs_free']}")
    print(f"  person slopes, optional - free:  {f['person_slopes']['optional_vs_free']}")
    print("  without the tape:", f["no_tape"])

    print("\nBETS, rounds with the tape seen")
    for name in TREATMENTS:
        x = b["by_treatment"][name]
        print(
            f"  {name:10s} with tape {_m(x['with_tape'], 1, 100)}%  with own forecast {_m(x['with_forecast'], 1, 100)}%  "
            f"amount E${_m(x['amount'])}  share of cash {_m(x['share_of_cash'])}%  all in {100 * x['all_in']:.1f}%  zero {100 * x['zero_bet']:.1f}%  correct {_m(x['bet_correct'], 1, 100)}%"
        )
        print(
            f"             E$ on |imbalance| {_b(x['amount_on_abs_imbalance'])}   signed share on imbalance {_b(x['signed_on_imbalance'])}   "
            f"pass-through {_b(x['pass_through'])}"
        )
    for key in ("pass_through_vs_free", "signed_slope_vs_free", "with_tape_vs_free", "bet_correct_vs_free", "investment_amount_vs_free", "investment_share_vs_free", "all_in_vs_free"):
        print(f"  {key:26s} mandatory {_b(b[key]['mandatory'], 3)}; optional {_b(b[key]['optional'], 3)}")
    print("  without the tape:", b["no_tape"])

    print("\nCOUNTS SHOWN versus TAPE ONLY (within person)")
    print(f"  forecast slope: tape only {_b(k['forecast_slope']['tape_only'])}; extra with counts {_b(k['forecast_slope']['extra_with_counts'])}")
    w = k["forecast_slope_within_person"]
    print(f"  forecast slope, person by person: {w['diff']:+.2f} (se {w['se']:.2f}, p {w['p']:.3f}, {w['people']} people, {100 * w['share_positive']:.0f}% positive)")
    for name in TREATMENTS:
        x = k["forecast_slope_by_treatment"][name]
        print(f"    {name:10s} tape only {_b(x['tape_only'])}; extra with counts {_b(x['extra_with_counts'])}")
    print(f"  bet slope:      tape only {_b(k['bet_slope']['tape_only'])}; extra with counts {_b(k['bet_slope']['extra_with_counts'])}")
    for key in ("gap_to_bayes", "right_side", "with_tape", "amount", "bet_correct", "wealth", "decision_seconds", "reveal_rate"):
        print(f"  {key:17s} {_p(k[key])}")

    print("\nEARNINGS per main round (E$)")
    for name in TREATMENTS:
        x = e["by_treatment"][name]
        print(f"  {name:10s} wealth {_m(x['wealth'])}  before fee {_m(x['gross'])}  fee {x['fee']:.1f}  bets correct {100 * x['bet_correct']:.1f}%")
    for key, x in e["by_tape"].items():
        print(f"  {key:22s} rounds {x['rounds']:4d} people {x['people']:2d}  wealth {x['wealth']:.1f}  before fee {x['gross']:.1f}  correct {100 * x['bet_correct']:.1f}%  bet E${x['amount']:.1f} ({x['share_of_cash']:.1f}% of cash)")
    print(f"  wealth vs free:     mandatory {_b(e['wealth_vs_free']['mandatory'])}; optional {_b(e['wealth_vs_free']['optional'])}")
    print(f"  before fee vs free: mandatory {_b(e['gross_vs_free']['mandatory'])}; optional {_b(e['gross_vs_free']['optional'])}")
    print(f"  benchmarks: { {k2: round(v2, 2) for k2, v2 in e['benchmarks'].items()} }")

    print("\nTIMING (median seconds)")
    for name in TREATMENTS:
        print(f"  {name:10s} {tm[name]}")


def main() -> dict:
    rounds = pd.read_csv(PROCESSED / "rounds.csv")
    people = pd.read_csv(PROCESSED / "participants.csv")
    flow = pd.read_csv(PROCESSED / "order_flow.csv")
    logs = [yaml.safe_load(open(PAYMENTS / f"session_log_{sid}.yaml")) for sid in sorted(rounds["session_id"].unique())]
    main_rounds = add_derived(rounds.loc[~rounds["is_practice"].astype(bool)])

    tape_stats = tapes(main_rounds, flow)
    results = {
        "sample": sample(people, main_rounds, logs),
        "tapes": tape_stats,
        "access": access(main_rounds),
        "forecasts": forecasts(main_rounds),
        "bets": bets(main_rounds),
        "summary": summary_effect(main_rounds),
        "earnings": earnings(main_rounds, tape_stats["theory_success"]),
        "timing": timing(main_rounds),
    }
    report(results)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dest = OUT_DIR / "pilot_summary.json"
    with open(dest, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSaved → {dest}")
    return results


if __name__ == "__main__":
    main()
