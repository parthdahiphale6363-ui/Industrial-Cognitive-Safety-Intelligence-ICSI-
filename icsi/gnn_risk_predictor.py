import os
import torch
from typing import Dict, Any, List
import networkx as nx

from icsi.gnn_model import SimpleGCN

class GNNRiskPredictor:
    """
    Advanced GNN-based risk prediction engine.
    Uses a lightweight pure-PyTorch GCN to classify node-level safety states.
    """
    def __init__(self, model_path: str = "models/stgcn_icsi_latest.pth"):
        self.model_path = model_path
        self.is_loaded = False
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    def load_weights(self) -> bool:
        """
        Loads the pre-trained weights from disk.
        If weights don't exist, initializes a fresh model for inference (dummy weights).
        """
        self.model = SimpleGCN(num_node_features=7, hidden_dim=32, num_classes=3).to(self.device)
        if os.path.exists(self.model_path):
            self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        self.model.eval()
        self.is_loaded = True
        return self.is_loaded

    def convert_nx_to_data(self, graph: nx.DiGraph, distance_threshold: float = 3.0) -> Dict[str, torch.Tensor]:
        """
        Converts the NetworkX Scene Graph format into tensors for the GCN.
        """
        nodes = list(graph.nodes(data=True))
        num_nodes = len(nodes)
        
        node_features = []
        node_indices = {}
        
        for i, (node_id, data) in enumerate(nodes):
            node_indices[node_id] = i
            
            # Extract features safely
            bbox = data.get("bbox", [0, 0, 0, 0])
            x = (bbox[0] + bbox[2]) / 2.0
            y = (bbox[1] + bbox[3]) / 2.0
            vx = data.get("velocity", (0.0, 0.0))[0]
            vy = data.get("velocity", (0.0, 0.0))[1]
            
            is_worker = 1.0 if data.get("label", "").lower() == "worker" else 0.0
            is_machine = 1.0 - is_worker
            
            # Base risk mapping (0=low, 1=med, 2=high)
            status_map = {"SAFE": 0.0, "WARNING": 0.5, "DANGER": 1.0}
            base_risk = status_map.get(data.get("status", "SAFE"), 0.0)
            
            node_features.append([x, y, vx, vy, is_worker, is_machine, base_risk])
            
        adj = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
        for i in range(num_nodes):
            adj[i, i] = 1.0 # self loops
            for j in range(i + 1, num_nodes):
                f_i = node_features[i]
                f_j = node_features[j]
                dist = ((f_i[0] - f_j[0])**2 + (f_i[1] - f_j[1])**2)**0.5
                if dist < distance_threshold:
                    adj[i, j] = 1.0
                    adj[j, i] = 1.0
                    
        # Normalize adjacency matrix
        if num_nodes > 0:
            degree = adj.sum(dim=1)
            d_inv_sqrt = torch.pow(degree, -0.5)
            d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
            d_mat_inv_sqrt = torch.diag(d_inv_sqrt)
            adj_norm = torch.mm(torch.mm(d_mat_inv_sqrt, adj), d_mat_inv_sqrt)
        else:
            adj_norm = adj

        return {
            "x": torch.tensor(node_features, dtype=torch.float32),
            "adj": adj_norm,
            "node_ids": [n[0] for n in nodes]
        }

    def predict_node_risks(self, graph: nx.DiGraph) -> Dict[str, float]:
        """
        Runs message-passing Graph Neural Network inference to output individual node risks.
        Returns Dict mapping worker/machine ID to risk probability of being high risk (class 2).
        """
        if not self.is_loaded:
            self.load_weights()
            
        if len(graph.nodes) == 0:
            return {}
            
        data = self.convert_nx_to_data(graph)
        x = data["x"].to(self.device)
        adj = data["adj"].to(self.device)
        node_ids = data["node_ids"]
        
        with torch.no_grad():
            logits = self.model(x, adj)
            probs = torch.softmax(logits, dim=1)
            
            # Probability of Class 2 (High Risk)
            high_risk_probs = probs[:, 2].cpu().numpy()
            
        return {node_ids[i]: float(high_risk_probs[i]) for i in range(len(node_ids))}

    def predict_temporal_collision(self, graph: nx.DiGraph, lookahead_frames: int = 30) -> List[Dict[str, Any]]:
        """
        Predicts edge-level collision hazards across a future sequence.
        (Placeholder for ST-GCN temporal dimension).
        """
        return []
