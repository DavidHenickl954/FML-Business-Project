import flwr as fl


def create_fedprox_strategy(
    mu=0.01,
    fraction_fit=1.0,
    min_clients=3,
):

    return fl.server.strategy.FedProx(

        proximal_mu=mu,

        fraction_fit=fraction_fit,

        min_fit_clients=min_clients,

        min_available_clients=
            min_clients,
    )