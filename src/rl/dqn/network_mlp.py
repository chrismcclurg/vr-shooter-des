import torch.nn.functional as F
from torch import nn


class MLPQ(nn.Module):
    def __init__(self, n_inputs, n_actions, n_hidden):
        super().__init__()
        self.d1 = nn.Linear(n_inputs, n_hidden)
        self.d2 = nn.Linear(n_hidden, n_hidden)
        self.out = nn.Linear(n_hidden, n_actions)
        for layer in (self.d1, self.d2, self.out):      # Glorot-uniform weights, zero bias
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.out(F.relu(self.d2(F.relu(self.d1(x)))))
