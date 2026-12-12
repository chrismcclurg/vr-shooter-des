"""The pretrained models reproduce the recorded results. Needs vr-shooter-data."""
import networkx as nx
import numpy as np
import pandas as pd
import pytest
import torch

from src.gnn import create_model, get_info
from src.gnn import test as evaluate
from src.utils.env import ez_hard, get_connection_matrix, get_nodeType, get_outside_nodes, get_weighted_shortest_paths
from src.utils.gnn import get_data, get_real
from src.utils.sho import derive_pids

INFO = get_info()
# written by src.gnn.test_real with the original TensorFlow models
PUBLISHED = pd.read_csv(INFO["output"] / "real_20260317_100330.csv").set_index("shooter")


def graph(location):
    A, order, _ = get_connection_matrix(location)
    A = np.array(A)
    G = nx.from_numpy_array(A)
    paths = get_weighted_shortest_paths(G, order, get_outside_nodes(location), 1)
    return A, order, G, paths, get_nodeType(location), torch.as_tensor(A, dtype=torch.float32)


def accuracy(split, data, adjacency):
    model, _, _ = create_model(64, len(INFO["features"]), path=INFO["weights"] / f"split_{split}.pt")
    return evaluate(model, data["X"], adjacency, data["y"], data["candidates"], ez_hard(data["types"]))[:3]


@pytest.mark.parametrize("shooter", PUBLISHED.index)
def test_real_incident(shooter):
    location = PUBLISHED.location[shooter]
    A, order, G, paths, hallway, adjacency = graph(location)
    data = get_real(A, G, paths, order, hallway, INFO["features"], location, shooter)
    mean = np.mean([accuracy(split, data, adjacency) for split in range(5)], axis=0)
    expected = PUBLISHED.loc[shooter, ["GNN_all", "GNN_easy", "GNN_hard"]].to_numpy(float)
    np.testing.assert_allclose(np.round(mean, 4), expected, atol=1e-4)


def test_participant_split():
    A, order, G, paths, hallway, adjacency = graph("columbine")
    pids = derive_pids(4)[2]
    data = get_data(A, G, paths, pids, order, hallway, INFO["features"], "test")
    # "Split 4 GNN" in models/gnn/model03/train/logs/
    np.testing.assert_allclose(np.round(accuracy(4, data, adjacency), 4), [0.7326, 0.8024, 0.6261])
