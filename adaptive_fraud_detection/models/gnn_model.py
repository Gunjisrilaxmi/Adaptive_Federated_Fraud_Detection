import torch
import torch.nn as nn
import torch.nn.functional as F


class FraudGNN(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int = 64, edge_attr_dim: int = 2):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(in_channels + edge_attr_dim, hidden_channels),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, 1)
        )

    def forward(self, x, edge_index, edge_attr):
        source, target = edge_index

        combined = torch.cat([
            x[source],
            edge_attr
        ], dim=1)

        return self.network(combined).squeeze()

    def predict_edge(self, x, edge_index, edge_attr):
        return torch.sigmoid(
            self.forward(x, edge_index, edge_attr)
        )