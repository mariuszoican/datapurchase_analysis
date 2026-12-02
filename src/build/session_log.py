"""Session logging: classify participants and write a YAML sidecar."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml


def nonempty(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip().str.lower()
    return text.notna() & ~text.isin({"", "nan", "<na>", "none", "nat"})


def classify_participants(
    people: pd.DataFrame, *, completed_pages: list[str]
) -> dict[str, pd.DataFrame]:
    """Split the participant table into completed / incomplete / never_started."""
    visited = people["participant.visited"].fillna(0).astype(int).eq(1)
    page = people["participant._current_page_name"].fillna("").astype(str).str.strip()
    completed = visited & page.isin(completed_pages)
    incomplete = visited & ~page.isin(completed_pages)
    never_started = ~visited
    return {
        "completed": people.loc[completed].copy(),
        "incomplete": people.loc[incomplete].copy(),
        "never_started": people.loc[never_started].copy(),
    }


def _row_summaries(df: pd.DataFrame) -> list[dict]:
    rows = []
    for _, r in df.sort_values("participant.time_started_utc").iterrows():
        rows.append(
            {
                "participant_code": r.get("participant.code"),
                "treatment": r.get("participant.treatment") or None,
                "page": r.get("participant._current_page_name") or None,
                "app": r.get("participant._current_app_name") or None,
                "index_in_pages": _as_int(r.get("participant._index_in_pages")),
                "time_started_utc": r.get("participant.time_started_utc") or None,
            }
        )
    return rows


def _as_int(value):
    try:
        if pd.isna(value) or value == "":
            return None
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _counts(series: pd.Series) -> dict:
    return {str(k): int(v) for k, v in series.value_counts().sort_index().items()}


def build_session_record(
    *,
    session: dict,
    groups: dict[str, pd.DataFrame],
    payments: pd.DataFrame | None,
    params: dict,
    exchange_rate: float,
    flags: list[str],
    processed_at: str | None = None,
) -> dict:
    completed = groups["completed"]
    incomplete = groups["incomplete"]
    never = groups["never_started"]
    started = pd.concat([completed, incomplete])
    payoffs = pd.to_numeric(completed.get("payoff_points"), errors="coerce")
    starts = pd.to_datetime(started["participant.time_started_utc"], errors="coerce")

    exp_sum = None
    total_sum = None
    if payments is not None and not payments.empty:
        exp_sum = round(float(payments["experimental_payoff"].sum()), 2)
        total_sum = round(float(payments["total_payment"].sum()), 2)

    return {
        "session_id": session["id"],
        "export_date": session["export_date"],
        "oTree_codes": list(session["oTree_codes"]),
        "session_config": _first(started.get("session.config.name")),
        "platform_commit": session.get("platform_commit"),
        "notes": session.get("notes", ""),
        "processed_at": processed_at or datetime.now(timezone.utc).isoformat(),
        "first_start_utc": None if starts.dropna().empty else str(starts.min()),
        "last_start_utc": None if starts.dropna().empty else str(starts.max()),
        "counts": {
            "slots_in_export": int(len(completed) + len(incomplete) + len(never)),
            "started": int(len(started)),
            "completed": int(len(completed)),
            "incomplete": int(len(incomplete)),
            "never_started": int(len(never)),
            "paid": int(len(payments)) if payments is not None else 0,
        },
        "treatments": {
            "started": _counts(started["participant.treatment"]),
            "completed": _counts(completed["participant.treatment"]),
        },
        "stopped_at": _counts(_stage(incomplete)),
        "stopped_at_by_treatment": {
            str(treatment): _counts(_stage(rows))
            for treatment, rows in incomplete.groupby("participant.treatment")
        },
        "payoffs_points": {
            "n": int(payoffs.notna().sum()),
            "min": None if payoffs.dropna().empty else float(payoffs.min()),
            "max": None if payoffs.dropna().empty else float(payoffs.max()),
            "mean": None if payoffs.dropna().empty else round(float(payoffs.mean()), 2),
        },
        "payments": {
            "participation_fee_cad": params["participation_fee"],
            "exchange_rate": exchange_rate,
            "experimental_payoff_cad_sum": exp_sum,
            "total_payment_cad_sum": total_sum,
        },
        "incomplete": _row_summaries(incomplete),
        "flags": flags,
    }


def _stage(people: pd.DataFrame) -> pd.Series:
    """Where a participant stopped, as app/page."""
    return (
        people["participant._current_app_name"].astype(str)
        + "/"
        + people["participant._current_page_name"].astype(str)
    )


def _first(series):
    if series is None:
        return None
    values = series.dropna()
    return None if values.empty else str(values.iloc[0])


def write_session_log(record: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(record, f, sort_keys=False, allow_unicode=True)
    return path


def format_stdout(record: dict) -> str:
    c = record["counts"]
    p = record["payments"]
    lines = [
        f"Session {record['session_id']}  (oTree {', '.join(record['oTree_codes'])}, "
        f"config {record['session_config']})",
        f"  started {c['started']}  completed {c['completed']}  "
        f"incomplete {c['incomplete']}  unused slots {c['never_started']}",
        f"  completed by treatment: {record['treatments']['completed']}",
        f"  stopped at: {record['stopped_at']}",
        f"  paid {c['paid']}  rate {p['exchange_rate']} CAD per E$  "
        f"experimental CAD {p['experimental_payoff_cad_sum']}  "
        f"total CAD {p['total_payment_cad_sum']}",
    ]
    if record.get("flags"):
        lines.append("  flags: " + "; ".join(record["flags"]))
    return "\n".join(lines)


def collect_quality_flags(
    *,
    groups: dict[str, pd.DataFrame],
    payments: pd.DataFrame,
) -> list[str]:
    flags: list[str] = []
    completed = groups["completed"]
    if completed.empty:
        flags.append("no completers")
        return flags

    has_id = nonempty(completed["participant.label"])
    if int((~has_id).sum()):
        flags.append(f"{int((~has_id).sum())} completers missing a Prolific ID")
    ids = completed.loc[has_id, "participant.label"].astype("string").str.strip()
    if ids.duplicated(keep=False).any():
        flags.append(f"{int(ids.duplicated(keep=False).sum())} completers share a Prolific ID")

    missing_pay = int(pd.to_numeric(completed["payoff_points"], errors="coerce").isna().sum())
    if missing_pay:
        flags.append(f"{missing_pay} completers have no selected-round payment")

    not_pc = pd.to_numeric(
        completed["intro.1.player.user_agent_is_pc"], errors="coerce"
    ).ne(1)
    if int(not_pc.sum()):
        flags.append(f"{int(not_pc.sum())} completers were not on a desktop browser")

    if not payments.empty and payments["total_payment"].isna().any():
        flags.append("payment rows with no amount")

    return flags
