"""Readers for the oTree exports of one registered session."""

from __future__ import annotations

import pandas as pd

from paths import raw_dir_for

CSV_READ_KW = dict(encoding="utf-8-sig", low_memory=False)

# Participant-level columns taken from all_apps_wide. The pilot config has no
# post-experiment app, so this file is the only one that carries the Prolific
# ID, the session's exchange rate, and the selected round's payment.
PEOPLE_COLUMNS = [
    "participant.code",
    "participant.label",
    "participant._index_in_pages",
    "participant._current_app_name",
    "participant._current_page_name",
    "participant.time_started_utc",
    "participant.visited",
    "participant.treatment",
    "participant.payoff_for_trade",
    "participant.payoff_for_bonuses",
    "session.code",
    "session.is_demo",
    "session.config.name",
    "session.config.real_world_currency_per_point",
    "intro.1.player.user_agent_browser",
    "intro.1.player.user_agent_os",
    "intro.1.player.user_agent_is_mobile",
    "intro.1.player.user_agent_is_tablet",
    "intro.1.player.user_agent_is_pc",
    "intro.1.player.attention_check_passed",
]


def read_export(session: dict, stem: str, **kwargs) -> pd.DataFrame:
    """Read data/raw/{id}/{stem}_{export_date}.csv, keeping the registered
    session codes only. Demo sessions are dropped twice over: by that list and
    by session.is_demo."""
    path = raw_dir_for(session) / f"{stem}_{session['export_date']}.csv"
    frame = pd.read_csv(path, **CSV_READ_KW, **kwargs)
    code_column = "session.code" if "session.code" in frame.columns else "session_code"
    frame = frame.loc[frame[code_column].isin(list(session["oTree_codes"]))]
    if "session.is_demo" in frame.columns:
        demo = pd.to_numeric(frame["session.is_demo"], errors="coerce").fillna(0)
        frame = frame.loc[demo.ne(1)]
    return frame.copy()


def load_people(session: dict) -> pd.DataFrame:
    """One row per participant slot of the session.

    ``payoff_points`` is what the SessionPayoff page showed: the wealth of the
    selected round plus that round's forecast bonus. oTree's own
    participant.payoff is not used, because the pilot config never writes it.
    """
    people = read_export(session, "all_apps_wide", usecols=PEOPLE_COLUMNS)
    trade = pd.to_numeric(people["participant.payoff_for_trade"], errors="coerce")
    bonus = pd.to_numeric(people["participant.payoff_for_bonuses"], errors="coerce")
    people["payoff_points"] = trade + bonus
    people["exchange_rate"] = pd.to_numeric(
        people["session.config.real_world_currency_per_point"], errors="coerce"
    )
    return people.reset_index(drop=True)


def session_exchange_rate(people: pd.DataFrame) -> float:
    """The single E$ to CAD rate of the session, as configured in oTree."""
    rates = people["exchange_rate"].dropna().unique()
    if len(rates) != 1:
        raise ValueError(f"Expected one exchange rate in the export, found {list(rates)}")
    return float(rates[0])


def page_times(session: dict) -> pd.DataFrame:
    """Seconds spent on each page, from the PageTimes export.

    oTree stamps the second a page was completed, so the time on a page is the
    gap to the page completed just before it. Resolution is one second.
    """
    path = raw_dir_for(session) / f"PageTimes-{session['export_date']}.csv"
    times = pd.read_csv(path, **CSV_READ_KW)
    times = times.loc[times["session_code"].isin(list(session["oTree_codes"]))].copy()
    times = times.sort_values(["participant_code", "page_index"])
    times["seconds"] = times.groupby("participant_code")["epoch_time_completed"].diff()
    return times.reset_index(drop=True)
