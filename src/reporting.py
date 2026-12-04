# reporting.py

import pandas as pd


def create_results_table(results):

    return pd.DataFrame(results)


def save_results(results, filename):

    df = pd.DataFrame(results)

    df.to_csv(
        filename,
        index=False
    )

    return df