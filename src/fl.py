# fl.py
from typing import Dict, List, Tuple

import flwr as fl
import numpy as np

from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

# ============================================================
# Utilities
# ============================================================

def get_model():
    """
    Logistic Regression equivalent using SGDClassifier.
    Supports incremental training required by FL.
    """
    model = SGDClassifier(
        loss="log_loss",
        learning_rate="constant",
        eta0=0.01,
        random_state=42,
    )

    return model


# ============================================================
# Flower Client
# ============================================================

class SklearnClient(fl.client.NumPyClient):

    def __init__(
        self,
        X_train,
        y_train,
        X_test,
        y_test,
        local_epochs=1,
    ):
        self.X_train = X_train
        self.y_train = y_train

        self.X_test = X_test
        self.y_test = y_test

        self.local_epochs = local_epochs

        self.model = get_model()

        # initialize coefficients
        self.model.partial_fit(
            self.X_train[:2],
            self.y_train[:2],
            classes=np.array([0, 1]),
        )

    # --------------------------------------------------------

    def get_parameters(self, config):

        return [
            self.model.coef_,
            self.model.intercept_,
        ]

    # --------------------------------------------------------

    def set_parameters(self, parameters):

        self.model.coef_ = parameters[0]
        self.model.intercept_ = parameters[1]

        self.model.classes_ = np.array([0, 1])

    # --------------------------------------------------------

    def fit(self, parameters, config):

        self.set_parameters(parameters)

        for _ in range(self.local_epochs):

            self.model.partial_fit(
                self.X_train,
                self.y_train,
            )

        return (
            self.get_parameters({}),
            len(self.X_train),
            {},
        )

    # --------------------------------------------------------

    def evaluate(self, parameters, config):

        self.set_parameters(parameters)

        y_pred = self.model.predict(
            self.X_test
        )

        y_prob = self.model.predict_proba(
            self.X_test
        )[:, 1]

        accuracy = accuracy_score(
            self.y_test,
            y_pred,
        )

        balanced_acc = balanced_accuracy_score(
            self.y_test,
            y_pred,
        )

        f1 = f1_score(
            self.y_test,
            y_pred,
        )

        roc_auc = roc_auc_score(
            self.y_test,
            y_prob,
        )

        return (
            float(1.0 - accuracy),
            len(self.X_test),
            {
                "accuracy": float(accuracy),
                "balanced_accuracy":
                    float(balanced_acc),
                "f1": float(f1),
                "roc_auc": float(roc_auc),
            },
        )


# ============================================================
# Metrics Aggregation
# ============================================================

def weighted_average(metrics):

    num_examples = [
        n for n, _ in metrics
    ]

    accuracy = (
        sum(
            n * m["accuracy"]
            for n, m in metrics
        )
        / sum(num_examples)
    )

    balanced_accuracy = (
        sum(
            n * m["balanced_accuracy"]
            for n, m in metrics
        )
        / sum(num_examples)
    )

    f1 = (
        sum(
            n * m["f1"]
            for n, m in metrics
        )
        / sum(num_examples)
    )

    roc_auc = (
        sum(
            n * m["roc_auc"]
            for n, m in metrics
        )
        / sum(num_examples)
    )

    return {
        "accuracy": accuracy,
        "balanced_accuracy":
            balanced_accuracy,
        "f1": f1,
        "roc_auc": roc_auc,
    }


# ============================================================
# Strategy
# ============================================================

def create_strategy(
    fraction_fit=1.0,
    fraction_evaluate=1.0,
    min_clients=2,
):

    strategy = fl.server.strategy.FedAvg(

        fraction_fit=fraction_fit,

        fraction_evaluate=
        fraction_evaluate,

        min_fit_clients=
        min_clients,

        min_evaluate_clients=
        min_clients,

        min_available_clients=
        min_clients,

        evaluate_metrics_aggregation_fn=
        weighted_average,
    )

    return strategy


# ============================================================
# Run Simulation (Flower 1.44)
# ============================================================

def run_fedavg(
    X_train,
    y_train,
    X_test,
    y_test,
    partitions,
    rounds=10,
    local_epochs=1,
    fraction_fit=1.0,
):

    # build clients
    clients = []

    for idx in partitions:

        client = SklearnClient(
            X_train=X_train[idx],
            y_train=y_train[idx],
            X_test=X_test,
            y_test=y_test,
            local_epochs=local_epochs,
        )

        clients.append(client)

    # --------------------------------------------------------
    # Flower client function
    # --------------------------------------------------------

    def client_fn(context):

        cid = int(context.node_config["partition-id"])

        return clients[cid]

    strategy = create_strategy(
        fraction_fit=fraction_fit,
        min_clients=len(clients),
    )

    backend_config = {
        "client_resources": {
            "num_cpus": 1,
        }
    }

    history = fl.simulation.run_simulation(
        client_fn=client_fn,
        num_supernodes=len(clients),
        config=fl.server.ServerConfig(
            num_rounds=rounds
        ),
        strategy=strategy,
        backend_config=backend_config,
    )

    return history