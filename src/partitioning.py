# partitioning.py

import numpy as np


def iid_partition(
    X,
    n_clients,
    random_state=42
):
    rng = np.random.default_rng(random_state)

    idx = np.arange(len(X))
    rng.shuffle(idx)

    return np.array_split(idx, n_clients)

def age_partition(
    age_series,
    n_clients,
):

    positions = np.argsort(
        age_series.to_numpy()
    )

    return np.array_split(
        positions,
        n_clients,
    )

def label_skew_partition(
    y,
    n_clients
):
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]

    partitions = []

    for i in range(n_clients):

        if i < n_clients // 2:
            client_idx = np.concatenate(
                [
                    idx0[
                        i::n_clients//2
                    ],
                    idx1[
                        i::(2*n_clients)
                    ]
                ]
            )
        else:
            client_idx = np.concatenate(
                [
                    idx1[
                        (i-n_clients//2)::n_clients//2
                    ],
                    idx0[
                        i::(2*n_clients)
                    ]
                ]
            )

        partitions.append(client_idx)

    return partitions