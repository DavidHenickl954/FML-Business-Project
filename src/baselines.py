from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
)

from sklearn.base import clone


def majority_baseline(y_test):

    prediction = [0] * len(y_test)

    return {
        "accuracy":
            accuracy_score(y_test, prediction),

        "f1":
            f1_score(
                y_test,
                prediction,
                zero_division=0,
            ),
    }


def train_local_model(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
):

    m = clone(model)

    m.fit(X_train, y_train)

    pred = m.predict(X_test)

    prob = m.predict_proba(X_test)[:, 1]

    return {
        "accuracy":
            accuracy_score(y_test, pred),

        "f1":
            f1_score(y_test, pred),

        "auc":
            roc_auc_score(y_test, prob),
    }


def train_centralized(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
):

    return train_local_model(
        model,
        X_train,
        y_train,
        X_test,
        y_test,
    )