"""
Read one registered session from data/raw/ and write a payment workbook.

Output: data/payments/payments_{session_id}.xlsx and session_log_{session_id}.yaml.

The amount is the one shown on the SessionPayoff page: the wealth of the
randomly selected main round plus that round's forecast bonus, in E$, times
the session's exchange rate. The Prolific ID is participant.label.
"""

from __future__ import annotations

import argparse
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

from exports import load_people, session_exchange_rate
from paths import (
    get_session,
    load_parameters,
    payments_xlsx_path,
    raw_dir_for,
    session_log_path,
)
from session_log import (
    build_session_record,
    classify_participants,
    collect_quality_flags,
    format_stdout,
    nonempty,
    write_session_log,
)

PAYMENT_COLUMNS = [
    "participant_code",
    "prolific_id",
    "payoff_points",
    "participation_fee",
    "experimental_payoff",
    "total_payment",
]


def money(value) -> float:
    return float(
        Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    )


def build_payments(
    completed: pd.DataFrame,
    *,
    exchange_rate: float,
    participation_fee: float,
) -> pd.DataFrame:
    if completed.empty:
        return pd.DataFrame(columns=PAYMENT_COLUMNS)

    out = pd.DataFrame(
        {
            "participant_code": completed["participant.code"].astype(str).str.strip(),
            "prolific_id": completed["participant.label"].astype("string").str.strip(),
            "payoff_points": pd.to_numeric(completed["payoff_points"], errors="coerce"),
        }
    )
    out.loc[~nonempty(out["prolific_id"]), "prolific_id"] = ""
    out["experimental_payoff"] = out["payoff_points"].map(
        lambda pts: money(float(pts) * exchange_rate) if pd.notna(pts) else None
    )
    out["participation_fee"] = money(participation_fee)
    out["total_payment"] = out.apply(
        lambda r: money(r["participation_fee"] + r["experimental_payoff"])
        if pd.notna(r["experimental_payoff"])
        else None,
        axis=1,
    )
    return (
        out[PAYMENT_COLUMNS]
        .sort_values(["participant_code"], kind="mergesort")
        .reset_index(drop=True)
    )


def write_payments_xlsx(payments: pd.DataFrame, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(dest, engine="openpyxl") as writer:
        payments.to_excel(writer, sheet_name="payments", index=False)
        ws = writer.sheets["payments"]
        for row in range(2, len(payments) + 2):
            ws[f"B{row}"].number_format = "@"
            for col in ("D", "E", "F"):
                ws[f"{col}{row}"].number_format = '"$"#,##0.00'
        ws.auto_filter.ref = ws.dimensions
        ws.freeze_panes = "A2"
    return dest


def process_payments(session_id: str) -> dict:
    session = get_session(session_id)
    params = load_parameters()
    raw_path = raw_dir_for(session)
    if not raw_path.is_dir():
        raise FileNotFoundError(
            f"Raw folder not found: {raw_path}. "
            "Drop the oTree CSVs under data/raw/{session_id}/ and register the session."
        )

    people = load_people(session)
    exchange_rate = session_exchange_rate(people)
    groups = classify_participants(
        people, completed_pages=list(params["completed_pages"])
    )
    payments = build_payments(
        groups["completed"],
        exchange_rate=exchange_rate,
        participation_fee=params["participation_fee"],
    )
    flags = collect_quality_flags(groups=groups, payments=payments)
    record = build_session_record(
        session=session,
        groups=groups,
        payments=payments,
        params=params,
        exchange_rate=exchange_rate,
        flags=flags,
    )

    xlsx_path = write_payments_xlsx(payments, payments_xlsx_path(session["id"]))
    write_session_log(record, session_log_path(session["id"]))

    print(format_stdout(record))
    print(f"  wrote {len(payments)} payments -> {xlsx_path}")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build the payment workbook for one registered session."
    )
    parser.add_argument(
        "--session",
        required=True,
        help="Session id from config/sessions.yaml",
    )
    args = parser.parse_args()
    process_payments(args.session)
