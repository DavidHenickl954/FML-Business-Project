import pandas as pd


def summarize_bank(df):

    return {
        "customers":
            len(df),

        "income_rate":
            (df["income"] == ">50K").mean(),

        "avg_age":
            df["age"].mean(),

        "avg_education":
            df["educational-num"].mean(),
    }


def compare_banks(bank_dict):

    rows = []

    for bank, df in bank_dict.items():

        stats = summarize_bank(df)

        stats["bank"] = bank

        rows.append(stats)

    return pd.DataFrame(rows)