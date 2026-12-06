import pandas as pd
import numpy as np


def logistic_feature_importance(
    model,
    feature_names,
):

    coef = model.coef_[0]

    importance = pd.DataFrame(
        {
            "feature":
                feature_names,

            "weight":
                coef,

            "abs_weight":
                np.abs(coef),
        }
    )

    return (
        importance
        .sort_values(
            "abs_weight",
            ascending=False
        )
        .reset_index(drop=True)
    )