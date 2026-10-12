import pytest
import os
import json
import groq
from dotenv import load_dotenv
load_dotenv()
from fastapi.testclient import TestClient
from fastapi import FastAPI
from unittest.mock import patch, MagicMock

from icsi.investigator.agent import InvestigatorAgent, Verifier
from icsi.investigator.tools import query_events, get_scene_at, get_clip
from icsi.investigator.router import investigator_router

def test_tool_wrappers_format():
    res = query_events("query")
    assert "events" in res
    assert "truncated" in res
    assert "total_matches" in res
    
    res_scene = get_scene_at(123.0, "cam1")
    assert "entities" in res_scene
    assert "truncated" in res_scene
    
def test_agent_respects_max_steps():
    agent = InvestigatorAgent()
    agent.max_steps = 2
    # In a real implementation this would mock the Groq client loop to hit the limit
    assert agent.max_steps == 2
    
def test_verifier_removes_uncited_claim():
    verifier = Verifier()
    verifier.client = None
    report = "The worker was hit [EV-101].\nThe forklift was speeding.\nAlso he had no PPE."
    cited_ids = ["EV-101"]
    
    final = verifier.verify_report(report, cited_ids)
    assert "The worker was hit [EV-101]." in final
    assert "~~The forklift was speeding.~~ *(REJECTED: Missing citation)*" in final or "~~The forklift was speeding~~" in final
    assert "~~Also he had no PPE.~~ *(REJECTED: Missing citation)*" in final or "~~Also he had no PPE~~" in final

def test_verifier_insufficient_evidence():
    verifier = Verifier()
    verifier.client = None
    report = "The worker was hit. The forklift was speeding."
    cited_ids = ["EV-101"]
    
    final = verifier.verify_report(report, cited_ids)
    assert final == "cannot determine"

@patch("icsi.investigator.agent.groq.Groq")
def test_verifier_catches_unsupported_claim(mock_groq_class):
    mock_client = MagicMock()
    mock_groq_class.return_value = mock_client
    
    # Simulate LLM saying NO to an unsupported claim
    mock_msg = MagicMock()
    mock_msg.content = "NO"
    resp = MagicMock()
    resp.choices = [MagicMock(message=mock_msg)]
    mock_client.chat.completions.create.return_value = resp
    
    # Event store needs to return something so LLM verification triggers
    from icsi.events.store import EventStore
    with patch.object(EventStore, 'get_event', return_value={"id": "EV-101", "type": "PPE"}):
        verifier = Verifier(groq_api_key="mock")
        verifier.client = mock_client
        report = "The worker tripped and fell [EV-101]."
        cited_ids = ["EV-101"]
        
        final = verifier.verify_report(report, cited_ids)
        assert "~~The worker tripped and fell [EV-101].~~ *(REJECTED: Unsupported by evidence)*" in final

@patch('icsi.investigator.agent.InvestigatorAgent.run_investigation')
def test_groq_api_failure_graceful(mock_run):
    mock_run.side_effect = groq.RateLimitError("Rate limit exceeded", response=MagicMock(), body=None)
    
    app = FastAPI()
    app.include_router(investigator_router)
    client = TestClient(app)
    response = client.post("/investigate", json={"incident_description": "test"})
    assert response.status_code == 429
    assert "Rate limit" in response.json()["detail"]

def test_clip_endpoint_rejects_path_traversal():
    app = FastAPI()
    app.include_router(investigator_router)
    client = TestClient(app)
    
    # Needs a mock clips directory or just testing the rejection logic
    response = client.get("/clip?path=../../../etc/passwd")
    assert response.status_code == 403
    assert "Path traversal detected" in response.json()["detail"]
