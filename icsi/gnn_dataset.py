"""
icsi/gnn_dataset.py — Synthetic dataset generation for Graph Neural Network training.
"""
import math
import random
import torch
from typing import Dict, Any, List

def generate_synthetic_graph_data(num_nodes: int = 10, distance_threshold: float = 3.0) -> Dict[str, torch.Tensor]:
    """
    Generates a synthetic graph representation of a scene for GNN training.
    Nodes: 
        Features: [x, y, vx, vy, is_worker, is_machine, base_risk] (7 dims)
    Edges:
        Created if distance between nodes < distance_threshold.
    Returns:
        Dict with 'x' (node features), 'adj' (adjacency matrix), 'labels' (target risks)
    """
    node_features = []
    labels = []
    
    positions = []
    
    for _ in range(num_nodes):
        x = random.uniform(0, 20.0)
        y = random.uniform(0, 20.0)
        vx = random.uniform(-1.0, 1.0)
        vy = random.uniform(-1.0, 1.0)
        
        is_worker = 1.0 if random.random() > 0.2 else 0.0
        is_machine = 1.0 - is_worker
        base_risk = random.uniform(0.0, 0.5)
        
        feat = [x, y, vx, vy, is_worker, is_machine, base_risk]
        node_features.append(feat)
        positions.append((x, y))
        
        # Ground truth label logic: 
        # Base risk is low (class 0). If machine and high velocity, high risk (class 2).
        speed = math.sqrt(vx**2 + vy**2)
        if is_machine and speed > 1.0:
            labels.append(2)
        elif is_worker and base_risk > 0.3:
            labels.append(1)
        else:
            labels.append(0)
            
    # Build adjacency matrix
    adj = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
    for i in range(num_nodes):
        adj[i, i] = 1.0 # Self loop
        for j in range(i + 1, num_nodes):
            dist = math.sqrt((positions[i][0] - positions[j][0])**2 + (positions[i][1] - positions[j][1])**2)
            if dist < distance_threshold:
                adj[i, j] = 1.0
                adj[j, i] = 1.0
                
                # Contextual risk escalation: worker near high-speed machine
                if (node_features[i][4] == 1.0 and node_features[j][5] == 1.0) or (node_features[j][4] == 1.0 and node_features[i][5] == 1.0):
                    labels[i] = max(labels[i], 1)
                    labels[j] = max(labels[j], 1)
                
    # Normalize adjacency matrix (D^-0.5 * A * D^-0.5)
    degree = adj.sum(dim=1)
    d_inv_sqrt = torch.pow(degree, -0.5)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
    d_mat_inv_sqrt = torch.diag(d_inv_sqrt)
    adj_norm = torch.mm(torch.mm(d_mat_inv_sqrt, adj), d_mat_inv_sqrt)
    
    return {
        "x": torch.tensor(node_features, dtype=torch.float32),
        "adj": adj_norm,
        "labels": torch.tensor(labels, dtype=torch.long)
    }

def generate_dataset(num_graphs: int = 100) -> List[Dict[str, torch.Tensor]]:
    return [generate_synthetic_graph_data(num_nodes=random.randint(5, 15)) for _ in range(num_graphs)]
