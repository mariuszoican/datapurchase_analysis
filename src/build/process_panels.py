"""
Build analysis files for the single-tape experiment.

For every include:true session this writes:

- data/processed/rounds.csv         one row per completer per round
- data/processed/participants.csv   one row per completer
- data/processed/order_flow.csv     every tape drawn for the session

Completers are participants whose last page is in parameters.completed_pages.
Practice rounds are kept and marked with is_practice. Demo session codes that
are not listed in config/sessions.yaml are dropped.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from exports import load_people, page_times, read_export
from paths import (
    get_session,
    load_parameters,
    load_sessions,
    order_flow_path,
    participants_path,
    rounds_path,
)
from session_log import classify_participants

# In the deployed task (platform commit 31ee622) the buy, sell and net counts
# were shown next to the tape in the rounds oTree stores as complexity "low".
# Rounds stored as "high" showed the tape alone.
SUMMARY_COMPLEXITY = "low"

ROUND_COLUMNS = [
    "session_id",
    "session_code",
    "participant_code",
    "round_number",
    "main_round",
    "is_practice",
    "payable_round",
    "selected_for_payment",
    "treatment",
    "show_summary",
    "alpha",
    "arrival_rate",
    "data_revealed",
    "skipped_data",
    "pay_for_data",
    "fee_paid",
    "cash_available",
    "reveal_seconds",
    "decision_seconds",
    "prob_high",
    "bayes_prob_high",
    "outcome_high",
    "forecast_error",
    "brier",
    "bet_high",
    "bet_correct",
    "investment_amount",
    "investment_share",
    "signed_investment",
    "signed_share",
    "asset_value",
    "orders",
    "n_orders",
    "n_buys",
    "n_sells",
    "imbalance",
    "sign_correct",
    "investment_payoff",
    "forecast_bonus",
    "forecast_bonus_chance",
    "round_payoff",
]

PARTICIPANT_COLUMNS = [
    "session_id",
    "session_code",
    "participant_code",
    "treatment",
    "device",
    "browser",
    "os",
    "attention_check_passed",
    "payoff_points",
    "payoff_cad",
    "minutes_total",
    "n_main_rounds",
    "n_revealed",
    "n_purchased",
]

DROP_WIDE = ["player.telemetry_payload"]


def as_bool(series: pd.Series) -> pd.Series:
    """oTree exports booleans as 0/1, 0.0/1.0, or true/false."""
    number = pd.to_numeric(series, errors="coerce")
    text = series.astype("string").str.strip().str.lower()
    out = pd.Series(pd.NA, index=series.index, dtype="boolean")
    out = out.mask(number.notna(), number.fillna(0).ne(0))
    out = out.mask(number.isna() & text.isin(["true", "yes"]), True)
    out = out.mask(number.isna() & text.isin(["false", "no"]), False)
    return out


def _num(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame[column], errors="coerce")


def _decision_seconds(times: pd.DataFrame) -> pd.DataFrame:
    """Seconds on the Trade page, by participant and round."""
    trade = times.loc[times["page_name"].eq("Trade")]
    return trade.rename(
        columns={"seconds": "decision_seconds"}
    )[["participant_code", "round_number", "decision_seconds"]]


def _person_table(
    people: pd.DataFrame, rounds: pd.DataFrame, times: pd.DataFrame, session_id: str
) -> pd.DataFrame:
    """One row per completer. The Prolific ID is left out on purpose: it is
    only needed to pay people, and lives in data/payments/."""
    out = pd.DataFrame(
        {
            "session_id": session_id,
            "session_code": people["session.code"],
            "participant_code": people["participant.code"],
            "treatment": people["participant.treatment"],
            "browser": people["intro.1.player.user_agent_browser"],
            "os": people["intro.1.player.user_agent_os"],
            "attention_check_passed": _num(
                people, "intro.1.player.attention_check_passed"
            ).astype("Int64"),
            "payoff_points": people["payoff_points"],
            "payoff_cad": (people["payoff_points"] * people["exchange_rate"]).round(2),
        }
    )
    mobile = _num(people, "intro.1.player.user_agent_is_mobile").eq(1)
    tablet = _num(people, "intro.1.player.user_agent_is_tablet").eq(1)
    out["device"] = np.select([mobile, tablet], ["mobile", "tablet"], default="desktop")

    span = times.groupby("participant_code")["epoch_time_completed"].agg(["min", "max"])
    minutes = ((span["max"] - span["min"]) / 60).round(1).rename("minutes_total")
    main = rounds.loc[rounds["is_practice"].ne(True)]
    counts = main.groupby("participant_code").agg(
        n_main_rounds=("round_number", "size"),
        n_revealed=("data_revealed", "sum"),
        n_purchased=("pay_for_data", "sum"),
    )
    out = out.merge(minutes, left_on="participant_code", right_index=True, how="left")
    out = out.merge(counts, left_on="participant_code", right_index=True, how="left")
    return out[PARTICIPANT_COLUMNS].sort_values("participant_code").reset_index(drop=True)


def process_one(session: dict, params: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    endowment = float(params["endowment"])
    people = load_people(session)
    groups = classify_participants(people, completed_pages=list(params["completed_pages"]))
    completed = groups["completed"]
    finished = set(completed["participant.code"])

    raw = read_export(session, "main", usecols=lambda c: c not in DROP_WIDE)
    raw = raw.loc[raw["participant.code"].isin(finished)].copy()

    out = pd.DataFrame(
        {
            "session_id": session["id"],
            "session_code": raw["session.code"],
            "participant_code": raw["participant.code"],
            "round_number": _num(raw, "subsession.round_number"),
            "payable_round": _num(raw, "player.payable_round"),
            "treatment": raw["player.treatment"].astype("string").str.strip(),
            "alpha": _num(raw, "player.alpha"),
            "arrival_rate": _num(raw, "player.arrival_rate"),
            "fee_paid": _num(raw, "player.fee_paid"),
            "reveal_seconds": _num(raw, "player.reveal_seconds"),
            "prob_high": _num(raw, "player.prob_high"),
            "bayes_prob_high": _num(raw, "player.bayes_prob_high"),
            "investment_amount": _num(raw, "player.investment_amount"),
            "asset_value": _num(raw, "player.asset_value"),
            "n_buys": _num(raw, "player.n_buys"),
            "n_sells": _num(raw, "player.n_sells"),
            "investment_payoff": _num(raw, "player.investment_payoff"),
            "forecast_bonus": _num(raw, "player.forecast_bonus"),
            "forecast_bonus_chance": _num(raw, "player.forecast_bonus_chance"),
            "round_payoff": _num(raw, "player.round_payoff"),
        }
    )
    # The tape is stored as a one-period list: [{"state": "H", "orders": "BSB…"}].
    out["orders"] = raw["player.order_flow"].map(lambda text: json.loads(text)[-1]["orders"])
    out["n_orders"] = out["orders"].str.len()

    complexity = raw["player.complexity"].astype("string").str.strip()
    out["show_summary"] = complexity.eq(SUMMARY_COMPLEXITY).astype("Int64")
    out["is_practice"] = as_bool(raw["player.is_practice"]).astype("boolean")
    for column in ("data_revealed", "skipped_data", "pay_for_data", "bet_high"):
        out[column] = as_bool(raw[f"player.{column}"]).astype("Int64")

    # Practice rounds are numbered first, so a main round's position is its
    # oTree round number minus the number of practice rounds.
    n_practice = int(out.loc[out["is_practice"].eq(True), "round_number"].max() or 0)
    main_mask = out["is_practice"].ne(True)
    out["main_round"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out.loc[main_mask, "main_round"] = (
        out.loc[main_mask, "round_number"] - n_practice
    ).astype("Int64")
    out["selected_for_payment"] = (
        main_mask & out["round_number"].eq(out["payable_round"])
    ).astype("Int64")

    out["cash_available"] = endowment - out["fee_paid"]
    out["investment_share"] = 100 * out["investment_amount"] / out["cash_available"]
    side = out["bet_high"].astype("float").mul(2).sub(1)  # +1 High, -1 Low
    out["signed_investment"] = side * out["investment_amount"]
    out["signed_share"] = side * out["investment_share"]

    out["outcome_high"] = out["asset_value"].eq(100).astype("Int64")
    out["bet_correct"] = out["bet_high"].eq(out["outcome_high"]).astype("Int64")
    out["forecast_error"] = out["prob_high"] / 100 - out["outcome_high"]
    out["brier"] = out["forecast_error"] ** 2
    out["imbalance"] = out["n_buys"] - out["n_sells"]
    out["sign_correct"] = np.where(
        out["imbalance"].eq(0),
        np.nan,
        np.where(out["imbalance"].gt(0), out["outcome_high"].eq(1), out["outcome_high"].eq(0)),
    )

    times = page_times(session)
    out = out.merge(
        _decision_seconds(times), on=["participant_code", "round_number"], how="left"
    )
    out = out.sort_values(["participant_code", "round_number"]).reset_index(drop=True)
    person = _person_table(completed, out, times, session["id"])

    flow = read_export(session, "main_custom_export")
    flow.insert(0, "session_id", session["id"])
    flow["completer"] = flow["participant_code"].isin(finished).astype(int)
    return out[ROUND_COLUMNS], person, flow.reset_index(drop=True)


def _audit(rounds: pd.DataFrame, params: dict) -> None:
    """Counts, and checks that the stored payoffs follow the task's rules.
    Any mismatch stops the build."""
    main = rounds.loc[rounds["is_practice"].ne(True)]
    print(
        "  completers by treatment:",
        main.groupby("participant_code")["treatment"].first().value_counts().to_dict(),
    )
    per_person = main.groupby("participant_code")["show_summary"].agg(["size", "sum"])
    off = int((per_person["size"].ne(24) | per_person["sum"].ne(12)).sum())
    print(f"  completers without 24 main rounds, 12 with the counts shown: {off}")
    print(
        "  reveal rate by treatment:",
        main.groupby("treatment")["data_revealed"].mean().round(3).to_dict(),
    )

    endowment = float(params["endowment"])
    wealth = (
        endowment
        - rounds["fee_paid"]
        + rounds["investment_amount"] * (2 * rounds["bet_correct"].astype(float) - 1)
    )
    alpha = rounds["alpha"]
    log_odds = rounds["imbalance"] * np.log((1 + alpha) / (1 - alpha))
    posterior = 1 / (1 + np.exp(-log_odds))
    paid = rounds["treatment"].eq("mandatory") | (
        rounds["treatment"].eq("optional") & rounds["pay_for_data"].eq(1)
    )
    fee_levels = rounds.loc[paid, "fee_paid"].unique()
    checks = {
        "wealth is not endowment - fee +/- bet": (wealth - rounds["investment_payoff"]).abs().gt(1e-6),
        "bet exceeds cash": rounds["investment_amount"].gt(rounds["cash_available"] + 1e-9),
        "Bayesian forecast does not reproduce": (posterior - rounds["bayes_prob_high"]).abs().gt(1e-9),
        "buys + sells is not the tape length": (rounds["n_buys"] + rounds["n_sells"]).ne(rounds["n_orders"]),
        "fee charged without a payment": rounds["fee_paid"].gt(0) & ~paid,
        "payment without a fee": rounds["fee_paid"].le(0) & paid,
        "round is not exactly one of revealed or skipped": rounds["data_revealed"].eq(rounds["skipped_data"]),
    }
    failed = {name: int(mask.sum()) for name, mask in checks.items() if int(mask.sum())}
    print(f"  fee charged: E${sorted(float(f) for f in fee_levels)}")
    if failed:
        raise SystemExit(f"Audit failed: {failed}")
    print(f"  arithmetic checks passed ({len(checks)} rules, {len(rounds):,} rows)")


def process_panels(*, only: list[str] | None = None) -> pd.DataFrame:
    params = load_parameters()
    sessions = [s for s in load_sessions() if s.get("include", False)]
    if only:
        only_set = set(only)
        sessions = [s for s in sessions if str(s["id"]) in only_set]
    if not sessions:
        raise SystemExit("No included sessions to build (check config/sessions.yaml).")

    round_frames = []
    people_frames = []
    flow_frames = []
    for entry in sessions:
        session = get_session(entry["id"])
        print(f"Panel {session['id']} (export {session['export_date']}, oTree {session['oTree_codes']})…")
        rounds, people, flow = process_one(session, params)
        print(f"  {len(rounds):,} round rows, {len(people)} completers, {len(flow):,} tapes drawn")
        _audit(rounds, params)
        round_frames.append(rounds)
        people_frames.append(people)
        flow_frames.append(flow)

    rounds = pd.concat(round_frames, ignore_index=True)
    people = pd.concat(people_frames, ignore_index=True)
    flow = pd.concat(flow_frames, ignore_index=True)
    for frame, dest in (
        (rounds, rounds_path()),
        (people, participants_path()),
        (flow, order_flow_path()),
    ):
        dest.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(dest, index=False)
        print(f"Wrote {len(frame):,} rows → {dest}")
    return rounds


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        nargs="+",
        help="Restrict to these session ids (still must have include: true)",
    )
    args = parser.parse_args()
    process_panels(only=args.only)
