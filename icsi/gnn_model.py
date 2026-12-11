"""
icsi/gnn_model.py — Lightweight Graph Convolutional Network (GCN) architecture.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class GraphConvolution(nn.Module):
    r"""
    Simple GCN layer: H^(l+1) = \sigma( D^{-0.5} A D^{-0.5} H^{(l)} W^{(l)} )
    Assumes `adj` is already normalized as D^{-0.5} A D^{-0.5}.
    """
    def __init__(self, in_features: int, out_features: int):
        super(GraphConvolution, self).__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        support = self.linear(x)
        output = torch.mm(adj, support)
        return output + self.bias


class SimpleGCN(nn.Module):
    def __init__(self, num_node_features: int, hidden_dim: int, num_classes: int):
        super(SimpleGCN, self).__init__()
        self.gc1 = GraphConvolution(num_node_features, hidden_dim)
        self.gc2 = GraphConvolution(hidden_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, num_classes)
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.gc1(x, adj))
        x = self.dropout(x)
        x = F.relu(self.gc2(x, adj))
        x = self.fc(x)
        return x # Return logits
