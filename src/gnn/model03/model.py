# -----------------------------------------------------------------------------
# CA McClurg
# Model definition for predicting shooter transitions
# -----------------------------------------------------------------------------

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.gnn.common import make_weighted_loss
from src.utils.paths import GNN_MODEL_DIR, ensure_dir


def _init(layer):
    """Glorot-uniform weights and zero bias."""
    nn.init.xavier_uniform_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class SageConv(nn.Module):
    """GraphSAGE with mean aggregation: each node is concatenated with the mean of itself and its
    neighbours, projected, L2-normalised and passed through ELU."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.linear = _init(nn.Linear(2 * inputs, outputs))

    def forward(self, x, A):
        """x (..., N, F), A (N, N) adjacency"""
        adjacency = (A != 0).to(x.dtype)
        adjacency.fill_diagonal_(1.0)                       # self-loops
        adjacency = adjacency.T                             # row = receiving node
        neighbourhood = (adjacency / adjacency.sum(1, keepdim=True)) @ x
        out = self.linear(torch.cat([x, neighbourhood], -1))
        out = out / out.pow(2).sum(-1, keepdim=True).clamp_min(1e-12).sqrt()
        return F.elu(out)


class OneHeadPredictor(nn.Module):
    def __init__(self, n_features, hidden_dim=64):
        super().__init__()
        self.gcn1 = SageConv(n_features, hidden_dim)
        self.gcn2 = SageConv(hidden_dim, hidden_dim)
        self.gcn3 = SageConv(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Sequential(
            _init(nn.Linear(hidden_dim, hidden_dim)),
            nn.ReLU(),
            nn.Dropout(0.1),
            _init(nn.Linear(hidden_dim, 1, bias=False)),
        )

    def forward(self, X, A):
        """Node embeddings."""
        x1 = self.dropout(self.gcn1(X, A))
        x2 = self.dropout(self.gcn2(x1, A) + x1)
        return self.dropout(self.gcn3(x2, A) + x2)

    def classify_edges(self, node_embs, c_batch):
        """Score candidate edges given node embeddings (B, N, H) and candidate neighbors (B, K).
        Padding (-1) is scored as node 0; callers that rank candidates must mask it."""
        neighbors = torch.as_tensor(c_batch, dtype=torch.long).clamp_min(0)
        rows = torch.arange(len(neighbors))[:, None]
        return self.classifier(node_embs[rows, neighbors]).squeeze(-1)


def _epoch(model, x, A, y, c, eh_mask, loss_fn, batch_size, optimizer=None):
    """One pass over the data, training if an optimizer is given. Returns the mean batch loss and
    the mean unweighted loss on the easy and on the hard decisions."""
    model.train(optimizer is not None)
    x = torch.as_tensor(x, dtype=torch.float32)
    y = torch.as_tensor(np.asarray(y), dtype=torch.long)
    eh_mask = torch.as_tensor(np.asarray(eh_mask), dtype=torch.long)
    total, subtotal = 0.0, [0.0, 0.0]
    starts = range(0, len(x), batch_size)

    for start in starts:
        batch = slice(start, start + batch_size)
        with torch.set_grad_enabled(optimizer is not None):
            logits = model.classify_edges(model(x[batch], A), c[batch])
            loss = loss_fn(y[batch], logits, eh_mask[batch])
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        total += loss.item()
        ce = F.cross_entropy(logits.detach(), y[batch], reduction="none")
        for is_hard in (0, 1):
            subset = ce[eh_mask[batch] == is_hard]
            if len(subset):
                subtotal[is_hard] += subset.mean().item()

    return total / len(starts), subtotal[0] / len(starts), subtotal[1] / len(starts)


def train(model, xTrain, A_tensor, yTrain, cTrain, optimizer, eh_mask, loss_fn, batch_size=32):
    return _epoch(model, xTrain, A_tensor, yTrain, cTrain, eh_mask, loss_fn, batch_size, optimizer)


def validate(model, xValid, A_tensor, yValid, cValid, eh_mask, loss_fn, batch_size=32):
    return _epoch(model, xValid, A_tensor, yValid, cValid, eh_mask, loss_fn, batch_size)


@torch.no_grad()
def test(model, xTest, A_tensor, yTest, cTest, eh_mask, batch_size=32):
    model.eval()
    n_samples = len(xTest)
    yPred = []
    yTrue = []

    for start_idx in range(0, n_samples, batch_size):
        end_idx = min(start_idx + batch_size, n_samples)
        x_batch = torch.as_tensor(xTest[start_idx:end_idx], dtype=torch.float32)
        c_batch = cTest[start_idx:end_idx]
        y_batch = yTest[start_idx:end_idx]

        logits = model.classify_edges(model(x_batch, A_tensor), c_batch)

        # Mask invalid neighbors
        masked_logits = logits.masked_fill(torch.as_tensor(c_batch) == -1, -1e9)
        # candidates with identical features score the same up to rounding: take the first of them
        best = masked_logits >= masked_logits.max(dim=-1, keepdim=True).values - 1e-4
        preds = best.int().argmax(dim=-1).numpy()

        # Collect outputs
        yPred.extend(c_batch[ix, xi] for ix, xi in enumerate(preds))
        yTrue.extend(c_batch[ix, xi] for ix, xi in enumerate(y_batch))

    yPred = np.array(yPred)
    yTrue = np.array(yTrue)
    eh_mask = np.asarray(eh_mask)
    easy, hard = eh_mask == 0, eh_mask == 1

    # Accuracies
    acc = np.mean(yPred == yTrue)
    acc_easy = np.mean(yPred[easy] == yTrue[easy]) if easy.any() else 0.0
    acc_hard = np.mean(yPred[hard] == yTrue[hard]) if hard.any() else 0.0

    return acc, acc_easy, acc_hard, yPred, yTrue


def create_model(hidden_dim, n_features, eh_train=None, path=None):
    model = OneHeadPredictor(n_features, hidden_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, eps=1e-7)
    if eh_train is not None:
        loss_fn = make_weighted_loss(eh_train)
        print(model)
        print(f"Parameters: {sum(p.numel() for p in model.parameters())}")
    else:
        loss_fn = None

    if path is not None:
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))

    return model, optimizer, loss_fn


def get_info():
    ans = dict()
    model_name = "model03"
    base_dir = ensure_dir(GNN_MODEL_DIR / model_name)
    ans['name'] = model_name
    ans['ref'] = base_dir
    ans['features'] = ['dir_sim', 'recency', 'has_target', 'betweenness', 'is_entrance', 'is_outside']
    ans['weights'] = ensure_dir(base_dir / "train" / "weights")
    ans['logs']    = ensure_dir(base_dir / "train" / "logs")
    ans['curves']  = ensure_dir(base_dir / "train" / "curves")
    ans['output']  = ensure_dir(base_dir / "test" / "logs")
    ans['greedy']  = ensure_dir(base_dir / "greedy" / "logs")
    return ans


@torch.no_grad()
def neighbor_probs(model, x_current, A_tensor, node_order, recency_col=1, exclude_node=200):
    """
    Compute transition probabilities over neighbors of the current node.

    Parameters
    ----------
    model : OneHeadPredictor
        Trained GNN model with a single classifier head.
    x_current : np.ndarray or torch.Tensor, shape (n_nodes, n_features)
        Current feature state for all nodes.
    A_tensor : torch.Tensor
        Adjacency matrix (shape n_nodes x n_nodes).
    node_order : list
        List mapping indices to node ids.
    recency_col : int
        Column index in x_current indicating recency (used to find current node).
    exclude_node : int
        Optional node id to exclude from selection (e.g., node 200 = outside).
    """
    model.eval()
    x_current = torch.as_tensor(x_current, dtype=torch.float32)
    shooter_idx = int(torch.argmax(x_current[:, recency_col]))  # Find most recent node

    neighbors_idx = torch.nonzero(A_tensor[shooter_idx] == 1).flatten().numpy()

    if neighbors_idx.size == 0:
        # No neighbors — fallback to uniform or return zeros
        return np.ones(len(node_order)) / len(node_order)

    # Compute logits for all nodes
    logits = model.classifier(model(x_current, A_tensor)).squeeze(-1)  # (N,)

    # Mask all non-neighbors to -inf
    valid_mask = torch.full((len(node_order),), -1e9)
    valid_mask[neighbors_idx] = 0

    # Optionally exclude a specific node (e.g., node 200)
    if exclude_node in node_order:
        valid_mask[node_order.index(exclude_node)] = -1e9

    probs = torch.softmax(logits + valid_mask, dim=0).numpy()

    # Renormalize to make sure neighbors sum to 1
    total_prob = probs[neighbors_idx].sum()
    if total_prob > 0:
        probs = probs / total_prob

    return probs
