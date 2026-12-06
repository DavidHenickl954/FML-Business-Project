import pandas as pd


def create_results_table(
    rows
):
    return pd.DataFrame(rows)


def create_bank_comparison_table(
    results
):

    return pd.DataFrame(
        results
    ).sort_values(
        ["bank", "model"]
    )


def save_csv(
    df,
    path
):

    df.to_csv(
        path,
        index=False,
    )