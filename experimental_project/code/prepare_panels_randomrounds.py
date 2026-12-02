"""January panel builder, pointed at the 2 December shuffled-round pilot.

Chart attributes (imbalance, lagged returns, whether the imbalance is
informative) are merged on series_round, the original January chart.
round_number stays the position in the session.
"""

import numpy as np
import pandas as pd

main_name = "main_2026-12-02"
post_name = "post_exp_2026-12-02"
pre_name = "intro_2026-12-02"

session_code = ["dlxko1jr"]

data = pd.read_csv(f"../data/{main_name}.csv")
meta = pd.read_csv("../../simulations/round_metadata.csv")
post_exp = pd.read_csv(f"../data/{post_name}.csv")
pre_exp = pd.read_csv(f"../data/{pre_name}.csv")

data = data[data["session.code"].isin(session_code)]
data = data[data["participant._current_page_name"].isin(["FinalForProlific"])]
data = data[data["player.round_type"] != "training"]

data["treated"] = np.where(data["player.condition"] == "treatment", 1, 0)
data["paid_round"] = np.where(data["player.round_type"] == "paid_data", 1, 0)
data["player.pay_for_data"] = data["player.pay_for_data"].fillna(-1)

post_exp = post_exp[
    post_exp["participant.code"].isin(
        data["participant.code"].drop_duplicates().tolist()
    )
]

post_exp["fin_quiz"] = (
    post_exp["player.num_correct_answers"] / post_exp["player.num_quiz_questions"]
)
post_exp["gender_female"] = np.where(post_exp["player.gender"] == "Female", 1, 0)
post_exp["finance_course"] = post_exp["player.course_financial"]
post_exp["age"] = post_exp["player.age"]
post_exp["trading_experience"] = post_exp["player.trading_experience"]
post_exp["risk_aversion"] = post_exp["player.hl_switch_point"]
post_exp["high_education"] = np.where(
    post_exp["player.education"].isin(
        [
            "MBA",
            "PhD",
            "master",
            "undergraduate: 1st year",
            "undergraduate: 2nd year",
            "undergraduate: 3rd year",
            "undergraduate: 3d year",
            "undergraduate: 4th year",
        ]
    ),
    1,
    0,
)

pre_exp = pre_exp[
    pre_exp["participant.code"].isin(
        data["participant.code"].drop_duplicates().tolist()
    )
]
pre_exp["self_literacy"] = pre_exp["player.self_assesment"]

data = data.merge(
    post_exp[
        [
            "participant.code",
            "fin_quiz",
            "gender_female",
            "finance_course",
            "age",
            "trading_experience",
            "risk_aversion",
            "high_education",
        ]
    ],
    on="participant.code",
    how="left",
)
data = data.merge(
    pre_exp[["participant.code", "self_literacy"]], on="participant.code", how="left"
)
data["overconfidence"] = data["self_literacy"] / 10 - data["fin_quiz"]

data = data.rename(
    columns={
        "participant.code": "participant_code",
        "player.investment_amount": "investment_amount",
        "player.data_available": "data_available",
        "player.pay_for_data": "pay_for_data",
        "player.inner_round_number": "round_number",
        "player.series_round": "series_round",
        "player.imbalance_was_informative": "informative",
        "player.imbalance_informative": "belief_informative",
        "player.return_forecast": "return_forecast",
    }
)

data["paid_dummy"] = np.where(
    (data["paid_round"] == 1) & (data["pay_for_data"] == 1), 1, 0
)
data["investment_share"] = (
    100 * data["investment_amount"] / np.where(data["paid_dummy"] == 1, 95, 100)
)

chart = meta[
    [
        "round_number",
        "last_imbalance_1",
        "last_return_1",
        "last_imbalance_2",
        "last_return_2",
        "last_imbalance_3",
        "last_return_3",
        "next_return",
    ]
].rename(columns={"round_number": "series_round"})
data = data.merge(chart, on="series_round", how="left")

data["imb_difference"] = data["last_imbalance_1"] - data["last_imbalance_2"]
data["return_difference"] = data["last_return_1"] - data["last_return_2"]

if data["last_imbalance_1"].isna().any():
    raise SystemExit("chart metadata failed to match series_round")

data.to_csv("../processed_panels_randomrounds.csv", index=False)
print(
    f"wrote {len(data)} rows, {data['participant_code'].nunique()} people, "
    f"treated {data.groupby('participant_code')['treated'].first().sum():.0f}"
)
