"""
tests/test_gnn.py — Tests for the Graph Neural Network predictor.
"""
import pytest
import networkx as nx
import torch

from icsi.gnn_model import SimpleGCN
from icsi.gnn_dataset import generate_synthetic_graph_data
from icsi.gnn_risk_predictor import GNNRiskPredictor

def test_gcn_forward_pass():
    model = SimpleGCN(num_node_features=7, hidden_dim=16, num_classes=3)
    data = generate_synthetic_graph_data(num_nodes=5)
    
    out = model(data["x"], data["adj"])
    assert out.shape == (5, 3) # 5 nodes, 3 classes

def test_risk_predictor_integration():
    predictor = GNNRiskPredictor(model_path="dummy_path.pth")
    predictor.load_weights()
    
    # Create mock scene graph
    G = nx.DiGraph()
    G.add_node("W1", label="worker", bbox=[0, 0, 10, 10], velocity=[0.5, 0.0], status="SAFE")
    G.add_node("M1", label="machine", bbox=[15, 0, 30, 20], velocity=[-1.0, 0.0], status="WARNING")
    
    risks = predictor.predict_node_risks(G)
    
    assert "W1" in risks
    assert "M1" in risks
    assert 0.0 <= risks["W1"] <= 1.0
    assert 0.0 <= risks["M1"] <= 1.0
