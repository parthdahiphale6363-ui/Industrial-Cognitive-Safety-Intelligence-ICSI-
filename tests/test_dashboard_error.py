import pytest
from fastapi.testclient import TestClient
from icsi.api_gateway import app
from unittest.mock import patch

client = TestClient(app)

def test_investigator_error_propagation():
    """Verify that an error inside the investigator is correctly returned in the API response."""
    with patch("icsi.investigator.router.InvestigatorAgent") as MockAgent:
        instance = MockAgent.return_value
        instance.run_investigation.return_value = {
            "report": "cannot determine",
            "tool_trace": [],
            "error": "Simulated rate limit error 429"
        }
        
        resp = client.post("/api/v1/investigator/investigate", json={
            "incident_description": "Test error bubbling"
        })
        
        assert resp.status_code == 200
        data = resp.json()
        assert "error" in data
        assert "Simulated rate limit error 429" in data["error"]
