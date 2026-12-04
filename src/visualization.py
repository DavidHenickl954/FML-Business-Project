# visualization.py

import matplotlib.pyplot as plt


def plot_metric(
    rounds,
    values,
    metric_name
):

    plt.figure(figsize=(8, 5))

    plt.plot(
        rounds,
        values,
        marker="o"
    )

    plt.title(metric_name)
    plt.xlabel("Round")
    plt.ylabel(metric_name)

    plt.grid(True)

    plt.show()