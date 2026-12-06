import matplotlib.pyplot as plt
import seaborn as sns


def plot_fl_metric(
    history,
    metric="accuracy"
):

    rounds = []
    values = []

    for r, v in history.metrics_distributed[
        metric
    ]:
        rounds.append(r)
        values.append(v)

    plt.plot(
        rounds,
        values,
        marker="o",
    )

    plt.xlabel("Round")
    plt.ylabel(metric)
    plt.grid(True)
    plt.show()


def plot_bank_comparison(df):

    sns.barplot(
        data=df,
        x="bank",
        y="auc",
        hue="model",
    )

    plt.show()