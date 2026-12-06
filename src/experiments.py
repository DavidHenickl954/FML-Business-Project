import pandas as pd


def simulate_small_bank(
    bank_df,
    n=1000,
    random_state=42,
):

    return bank_df.sample(
        n=n,
        random_state=random_state,
    )


def cross_bank_test(
    model,
    X_test,
    y_test,
):

    pred = model.predict(X_test)

    from sklearn.metrics import (
        accuracy_score,
        f1_score,
    )

    return {
        "accuracy":
            accuracy_score(
                y_test,
                pred
            ),

        "f1":
            f1_score(
                y_test,
                pred
            ),
    }