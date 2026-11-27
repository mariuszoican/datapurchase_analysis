"""
Build analysis files for the binomial-asset experiment.

For every include:true session this writes:

- data/processed/rounds.csv         one row per completer per round
- data/processed/participants.csv   one row per completer
- data/processed/order_flow.csv     the market series, one row per period

Completers are participants whose last page is in parameters.completed_pages.
Practice rounds are kept and marked with is_practice. Demo session codes that
are not listed in config/sessions.yaml are dropped.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from paths import (
    get_session,
    load_parameters,
    load_sessions,
    order_flow_path,
    participants_path,
    raw_dir_for,
    rounds_path,
)
from session_log import CSV_READ_KW

HIGH_EDUCATION = [
    "MBA",
    "PhD",
    "master",
    "undergraduate: 1st year",
    "undergraduate: 2nd year",
    "undergraduate: 3rd year",
    "undergraduate: 3d year",
    "undergraduate: 4th year",
]

# Wide columns that are large and are stored, in long form, in order_flow.csv.
DROP_WIDE = ["player.order_flow", "player.telemetry_payload"]

ROUND_COLUMNS = [
    "session_id",
    "session_code",
    "participant_code",
    "round_number",
    "main_round",
    "is_practice",
    "series_id",
    "payable_round",
    "selected_for_payment",
    "treatment",
    "complexity",
    "complexity_high",
    "informed",
    "alpha",
    "arrival_rate",
    "history_length",
    "data_revealed",
    "skipped_data",
    "pay_for_data",
    "fee_paid",
    "cash_available",
    "reveal_seconds",
    "belief_informative",
    "belief_confidence",
    "belief_correct",
    "prob_high",
    "outcome_high",
    "forecast_error",
    "brier",
    "investment_amount",
    "investment_share",
    "asset_value",
    "n_buys",
    "n_sells",
    "imbalance",
    "sign_correct",
    "bayes_prob_informed",
    "bayes_prob_high",
    "investment_payoff",
    "belief_bonus",
    "forecast_bonus",
    "forecast_bonus_chance",
    "round_payoff",
]

PARTICIPANT_COLUMNS = [
    "session_id",
    "session_code",
    "participant_code",
    "treatment",
    "crt_score",
    "crt_predicted",
    "crt_overconfidence",
    "risk_aversion",
    "gender_female",
    "age",
    "education",
    "high_education",
    "finance_course",
    "trading_experience",
    "nationality",
    "study_major",
    "email",
    "student_id",
    "payoff_points",
    "n_main_rounds",
    "n_revealed",
    "n_purchased",
]


def as_bool(series: pd.Series) -> pd.Series:
    """oTree exports booleans as 0/1, 0.0/1.0, or true/false."""
    number = pd.to_numeric(series, errors="coerce")
    text = series.astype("string").str.strip().str.lower()
    out = pd.Series(pd.NA, index=series.index, dtype="boolean")
    out = out.mask(number.notna(), number.fillna(0).ne(0))
    out = out.mask(number.isna() & text.isin(["true", "yes"]), True)
    out = out.mask(number.isna() & text.isin(["false", "no"]), False)
    return out


def _read(path, **kwargs) -> pd.DataFrame:
    frame = pd.read_csv(path, **CSV_READ_KW, **kwargs)
    if "session.is_demo" in frame.columns:
        demo = pd.to_numeric(frame["session.is_demo"], errors="coerce").fillna(0)
        frame = frame.loc[demo.ne(1)].copy()
    return frame


def _completers(post_exp: pd.DataFrame, pages: list[str]) -> pd.DataFrame:
    page = post_exp["participant._current_page_name"].fillna("").astype(str).str.strip()
    return post_exp.loc[page.isin(pages)].copy()


def _person_table(post_exp: pd.DataFrame, rounds: pd.DataFrame, session_id: str) -> pd.DataFrame:
    people = post_exp.copy()
    people["session_id"] = session_id
    people["session_code"] = people["session.code"]
    people["participant_code"] = people["participant.code"]
    treatment = rounds.groupby("participant_code")["treatment"].first()
    people["treatment"] = people["participant_code"].map(treatment)
    people["crt_score"] = pd.to_numeric(people["player.crt_score"], errors="coerce")
    people["crt_predicted"] = pd.to_numeric(people["player.crt_predicted"], errors="coerce")
    people["crt_overconfidence"] = people["crt_predicted"] - people["crt_score"]
    people["risk_aversion"] = pd.to_numeric(people["player.hl_switch_point"], errors="coerce")
    people["gender_female"] = np.where(people["player.gender"].astype(str).eq("Female"), 1, 0)
    people["age"] = pd.to_numeric(people["player.age"], errors="coerce")
    people["education"] = people["player.education"]
    people["high_education"] = np.where(people["education"].isin(HIGH_EDUCATION), 1, 0)
    people["finance_course"] = as_bool(people["player.course_financial"]).astype("Int64")
    people["trading_experience"] = as_bool(people["player.trading_experience"]).astype("Int64")
    people["nationality"] = people["player.nationality"]
    people["study_major"] = people["player.study_major"]
    people["email"] = people["player.email"]
    people["student_id"] = people["player.student_id"]
    people["payoff_points"] = pd.to_numeric(people["participant.payoff"], errors="coerce")

    main = rounds.loc[~rounds["is_practice"].astype(bool)]
    counts = main.groupby("participant_code").agg(
        n_main_rounds=("round_number", "size"),
        n_revealed=("data_revealed", "sum"),
        n_purchased=("pay_for_data", "sum"),
    )
    people = people.merge(counts, left_on="participant_code", right_index=True, how="left")
    keep = [c for c in PARTICIPANT_COLUMNS if c in people.columns]
    return people[keep].sort_values("participant_code").reset_index(drop=True)


def process_one(session: dict, params: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_path = raw_dir_for(session)
    date = session["export_date"]
    codes = list(session["oTree_codes"])
    endowment = float(params["endowment"])

    rounds = _read(
        raw_path / f"main_{date}.csv",
        usecols=lambda c: c not in DROP_WIDE,
    )
    post_exp = _read(raw_path / f"post_exp_{date}.csv")
    rounds = rounds[rounds["session.code"].isin(codes)].copy()
    post_exp = post_exp[post_exp["session.code"].isin(codes)].copy()
    finished = set(_completers(post_exp, list(params["completed_pages"]))["participant.code"])
    rounds = rounds[rounds["participant.code"].isin(finished)].copy()
    post_exp = post_exp[post_exp["participant.code"].isin(finished)].copy()

    out = pd.DataFrame(
        {
            "session_id": session["id"],
            "session_code": rounds["session.code"],
            "participant_code": rounds["participant.code"],
            "round_number": pd.to_numeric(rounds["subsession.round_number"], errors="coerce"),
            "series_id": pd.to_numeric(rounds["player.series_id"], errors="coerce"),
            "payable_round": pd.to_numeric(rounds["player.payable_round"], errors="coerce"),
            "treatment": rounds["player.treatment"].astype("string").str.strip(),
            "complexity": rounds["player.complexity"].astype("string").str.strip(),
            "alpha": pd.to_numeric(rounds["player.alpha"], errors="coerce"),
            "arrival_rate": pd.to_numeric(rounds["player.arrival_rate"], errors="coerce"),
            "history_length": pd.to_numeric(rounds["player.history_length"], errors="coerce"),
            "fee_paid": pd.to_numeric(rounds["player.fee_paid"], errors="coerce"),
            "reveal_seconds": pd.to_numeric(rounds["player.reveal_seconds"], errors="coerce"),
            "belief_confidence": pd.to_numeric(rounds["player.belief_confidence"], errors="coerce"),
            "prob_high": pd.to_numeric(rounds["player.prob_high"], errors="coerce"),
            "investment_amount": pd.to_numeric(rounds["player.investment_amount"], errors="coerce"),
            "asset_value": pd.to_numeric(rounds["player.asset_value"], errors="coerce"),
            "n_buys": pd.to_numeric(rounds["player.n_buys"], errors="coerce"),
            "n_sells": pd.to_numeric(rounds["player.n_sells"], errors="coerce"),
            "bayes_prob_informed": pd.to_numeric(rounds["player.bayes_prob_informed"], errors="coerce"),
            "bayes_prob_high": pd.to_numeric(rounds["player.bayes_prob_high"], errors="coerce"),
            "investment_payoff": pd.to_numeric(rounds["player.investment_payoff"], errors="coerce"),
            "belief_bonus": pd.to_numeric(rounds["player.belief_bonus"], errors="coerce"),
            "forecast_bonus": pd.to_numeric(rounds["player.forecast_bonus"], errors="coerce"),
            "forecast_bonus_chance": pd.to_numeric(rounds["player.forecast_bonus_chance"], errors="coerce"),
            "round_payoff": pd.to_numeric(rounds["player.round_payoff"], errors="coerce"),
        }
    )
    out["is_practice"] = as_bool(rounds["player.is_practice"]).astype("boolean")
    out["data_revealed"] = as_bool(rounds["player.data_revealed"]).astype("boolean")
    out["skipped_data"] = as_bool(rounds["player.skipped_data"]).astype("boolean")
    out["pay_for_data"] = as_bool(rounds["player.pay_for_data"]).astype("boolean")
    out["informed"] = as_bool(rounds["player.informed"]).astype("Int64")
    belief = as_bool(rounds["player.imbalance_informative"])
    out["belief_informative"] = belief.astype("Int64")
    # Practice rounds are numbered first, so a main round's position is its
    # oTree round number minus the number of practice rounds.
    n_practice = int(out.loc[out["is_practice"].eq(True), "round_number"].max() or 0)
    out["main_round"] = pd.Series(pd.NA, index=out.index, dtype="Float64")
    main_mask = out["is_practice"].ne(True)
    out.loc[main_mask, "main_round"] = out.loc[main_mask, "round_number"] - n_practice
    out["main_round"] = out["main_round"].astype("Int64")
    out["selected_for_payment"] = (
        out["is_practice"].ne(True) & out["round_number"].eq(out["payable_round"])
    ).astype("Int64")
    out["complexity_high"] = out["complexity"].eq("high").astype("Int64")
    out["cash_available"] = endowment - out["fee_paid"]
    out["investment_share"] = np.where(
        out["cash_available"].gt(0),
        100 * out["investment_amount"] / out["cash_available"],
        np.nan,
    )
    out["outcome_high"] = out["asset_value"].eq(100).astype("Int64")
    forecast = out["prob_high"] / 100
    out["forecast_error"] = forecast - out["outcome_high"]
    out["brier"] = out["forecast_error"] ** 2
    out["imbalance"] = out["n_buys"] - out["n_sells"]
    out["sign_correct"] = np.where(
        out["imbalance"].eq(0),
        np.nan,
        np.where(out["imbalance"].gt(0), out["outcome_high"].eq(1), out["outcome_high"].eq(0)),
    )
    saw = out["data_revealed"].eq(True) & out["belief_informative"].notna()
    out["belief_correct"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out.loc[saw, "belief_correct"] = (
        out.loc[saw, "belief_informative"].eq(out.loc[saw, "informed"]).astype("Int64")
    )

    out = out.sort_values(["participant_code", "round_number"]).reset_index(drop=True)
    people = _person_table(post_exp, out, session["id"])
    return out[ROUND_COLUMNS], people


def load_order_flow(session: dict) -> pd.DataFrame:
    raw_path = raw_dir_for(session)
    path = raw_path / f"main_custom_export_{session['export_date']}.csv"
    flow = pd.read_csv(path, **CSV_READ_KW)
    flow = flow[flow["session_code"].isin(list(session["oTree_codes"]))].copy()
    flow.insert(0, "session_id", session["id"])
    return flow.reset_index(drop=True)


def _audit(rounds: pd.DataFrame) -> None:
    main = rounds.loc[rounds["is_practice"].ne(True)]
    print(
        "  completers by treatment:",
        main.groupby("participant_code")["treatment"].first().value_counts().to_dict(),
    )
    cells = (
        main.groupby(["participant_code", "informed", "complexity_high"])
        .size()
        .rename("n")
        .reset_index()
    )
    off = cells.loc[cells["n"].ne(6)]
    print(f"  regime x complexity cells not equal to 6: {len(off)}")
    reveal = main.groupby("treatment")["data_revealed"].mean().round(3).to_dict()
    print("  reveal rate by treatment:", reveal)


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
        rounds, people = process_one(session, params)
        flow = load_order_flow(session)
        print(f"  {len(rounds):,} round rows, {len(people)} completers, {len(flow):,} order-flow rows")
        _audit(rounds)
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
