from types import SimpleNamespace

import flwr as fl
import numpy as np

from flwr.client import ClientApp
from flwr.server import (
    ServerApp,
    ServerAppComponents,
    ServerConfig,
)
from flwr.simulation import run_simulation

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

    # --------------------------------------------------
    # Create clients
    # --------------------------------------------------

    clients = []

    for idx in partitions:

        clients.append(
            SklearnClient(
                X_train=X_train[idx],
                y_train=y_train[idx],
                X_test=X_test,
                y_test=y_test,
                local_epochs=local_epochs,
            )
        )

    # --------------------------------------------------
    # Metrics storage
    # --------------------------------------------------

    metrics_history = {
        "accuracy": [],
        "balanced_accuracy": [],
        "f1": [],
        "roc_auc": [],
    }

    # NEU: hier merken wir uns die Gewichte des globalen Modells
    # nach der letzten Runde (wird in evaluate_fn befuellt)
    final_parameters = {}

    # --------------------------------------------------
    # Evaluation Function
    # --------------------------------------------------

    def evaluate_fn(
        server_round,
        parameters,
        config,
    ):

        model = get_model()

        model.partial_fit(
            X_test[:2],
            y_test[:2],
            classes=np.array([0, 1]),
        )

        model.coef_ = parameters[0]
        model.intercept_ = parameters[1]
        model.classes_ = np.array([0, 1])

        # NEU: aktuelle globale Gewichte sichern (die letzte Runde ueberschreibt die vorherigen)
        final_parameters["coef"] = parameters[0].copy()
        final_parameters["intercept"] = parameters[1].copy()

        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(
            y_test,
            pred,
        )

        bal_acc = balanced_accuracy_score(
            y_test,
            pred,
        )

        f1 = f1_score(
            y_test,
            pred,
        )

        auc = roc_auc_score(
            y_test,
            prob,
        )

        metrics_history["accuracy"].append(
            (server_round, float(acc))
        )

        metrics_history[
            "balanced_accuracy"
        ].append(
            (server_round, float(bal_acc))
        )

        metrics_history["f1"].append(
            (server_round, float(f1))
        )

        metrics_history["roc_auc"].append(
            (server_round, float(auc))
        )

        return 0.0, {
            "accuracy": float(acc),
            "balanced_accuracy": float(
                bal_acc
            ),
            "f1": float(f1),
            "roc_auc": float(auc),
        }

    # --------------------------------------------------
    # Client factory
    # --------------------------------------------------

    def client_fn(context):

        cid = int(
            context.node_config[
                "partition-id"
            ]
        )

        return clients[cid].to_client()

    client_app = ClientApp(
        client_fn=client_fn
    )

    # --------------------------------------------------
    # Strategy
    # --------------------------------------------------

    strategy = fl.server.strategy.FedAvg(

        fraction_fit=fraction_fit,

        fraction_evaluate=1.0,

        # GEAENDERT: vorher stand hier len(clients). Dann trainieren IMMER alle
        # Clients, egal was fraction_fit sagt (Flower nimmt das Maximum aus beidem).
        # So wird fraction_fit=0.5 wirklich zu "die Haelfte der Clients pro Runde".
        min_fit_clients=max(1, int(len(clients) * fraction_fit)),

        min_evaluate_clients=len(clients),

        min_available_clients=len(clients),

        evaluate_fn=evaluate_fn,
    )

    # --------------------------------------------------
    # Server
    # --------------------------------------------------

    def server_fn(context):

        return ServerAppComponents(
            strategy=strategy,

            config=ServerConfig(
                num_rounds=rounds
            ),
        )

    server_app = ServerApp(
        server_fn=server_fn
    )

    # --------------------------------------------------
    # Run Simulation
    # --------------------------------------------------

    run_simulation(

        server_app=server_app,

        client_app=client_app,

        num_supernodes=len(clients),

        backend_config={
            "client_resources": {
                "num_cpus": 1,
            }
        },
    )

    # --------------------------------------------------
    # Build history-like object
    # --------------------------------------------------

    history = SimpleNamespace()

    history.metrics_distributed = (
        metrics_history
    )

    # NEU: fertiges globales Modell zurueckgeben
    history.final_parameters = final_parameters

    return history
