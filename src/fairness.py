import pandas as pd
from sklearn.metrics import recall_score


def group_recall(
    y_true,
    y_pred,
    sensitive_feature,
):

    result = {}

    for group in pd.Series(
        sensitive_feature
    ).unique():

        mask = sensitive_feature == group

        result[group] = recall_score(
            y_true[mask],
            y_pred[mask],
        )

    return result


def demographic_parity(
    y_pred,
    sensitive_feature,
):

    rates = {}

    for group in pd.Series(
        sensitive_feature
    ).unique():

        mask = sensitive_feature == group

        rates[group] = y_pred[mask].mean()

    return rates


def equal_opportunity(
    y_true,
    y_pred,
    sensitive_feature,
):

    return group_recall(
        y_true,
        y_pred,
        sensitive_feature,
    )