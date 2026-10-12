import pytest
import os
import sys
import json
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "training"))
import registry

@pytest.fixture
def mock_registry_file(tmp_path):
    registry_path = tmp_path / "registry_meta.json"
    registry_data = {
        "active_model_path": "yolov8n.pt",
        "versions": [
            {
                "version_id": "v1.0",
                "weights_path": "yolov8n.pt",
                "map50": 0.50,
                "timestamp": "2023-01-01T00:00:00Z"
            }
        ]
    }
    with open(registry_path, 'w') as f:
        json.dump(registry_data, f)
        
    return registry_path

def test_promote_model_success(mock_registry_file):
    # Higher mAP50 should be promoted
    promoted = registry.promote_model("new_weights.pt", 0.60, custom_path=str(mock_registry_file))
    assert promoted is True
    
    # Check if updated
    with open(mock_registry_file, 'r') as f:
        data = json.load(f)
    assert data["active_model_path"] == "new_weights.pt"
    assert len(data["versions"]) == 2

def test_promote_model_rejected(mock_registry_file):
    # Lower mAP50 should be rejected
    promoted = registry.promote_model("bad_weights.pt", 0.40, custom_path=str(mock_registry_file))
    assert promoted is False
    
    # Check if NOT updated
    with open(mock_registry_file, 'r') as f:
        data = json.load(f)
    assert data["active_model_path"] == "yolov8n.pt"
    assert len(data["versions"]) == 1

def test_rollback(mock_registry_file):
    # Promote first
    registry.promote_model("new_weights.pt", 0.60, custom_path=str(mock_registry_file))
    
    # Then rollback
    rolled_back = registry.rollback(custom_path=str(mock_registry_file))
    assert rolled_back is True
    
    with open(mock_registry_file, 'r') as f:
        data = json.load(f)
        
    assert data["active_model_path"] == "yolov8n.pt"
