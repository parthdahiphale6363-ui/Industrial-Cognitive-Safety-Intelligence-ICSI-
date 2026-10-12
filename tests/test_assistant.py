"""
tests/test_assistant.py — Integration tests for Groq assistant using a mocked client.
"""
import pytest
import json
from unittest.mock import patch, MagicMock

# Set API key for testing
import os
os.environ["GROQ_API_KEY"] = "mock_key"
import icsi.groq_service
icsi.groq_service.GROQ_API_KEY = "mock_key"

from icsi.groq_service import chat_stream, _sessions
from icsi.assistant.tools import query_events, reset_tracker

@pytest.fixture(autouse=True)
def clear_sessions():
    _sessions.clear()
    yield

@pytest.mark.anyio
@patch("icsi.groq_service.requests.post")
async def test_assistant_basic_chat(mock_post):
    # Mock normal text response
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "Hello, I am the safety assistant."
                }
            }
        ]
    }
    mock_post.return_value = mock_resp
    
    stream = chat_stream("test_session_1", "Hello")
    
    chunks = []
    async for chunk in stream:
        chunks.append(chunk)
        
    assert len(chunks) > 0
    assert "data: " in chunks[0]
    # Check session history
    assert "test_session_1" in _sessions
    assert len(_sessions["test_session_1"]) == 3 # System, User, Assistant

@pytest.mark.anyio
@patch("icsi.groq_service.requests.post")
async def test_assistant_tool_call(mock_post):
    # First response is a tool call to query_events
    mock_resp1 = MagicMock()
    mock_resp1.status_code = 200
    mock_resp1.json.return_value = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_123",
                            "type": "function",
                            "function": {
                                "name": "query_events",
                                "arguments": '{"severity": "HIGH"}'
                            }
                        }
                    ]
                }
            }
        ]
    }
    
    # Second response is the final text after tool execution
    mock_resp2 = MagicMock()
    mock_resp2.status_code = 200
    mock_resp2.json.return_value = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "You have 5 high risk events."
                }
            }
        ]
    }
    
    mock_post.side_effect = [mock_resp1, mock_resp2]
    
    stream = chat_stream("test_session_2", "How many high risk events?")
    
    chunks = []
    async for chunk in stream:
        chunks.append(chunk)
        
    assert len(chunks) > 0
    
    # Check session history contains tool result
    session = _sessions["test_session_2"]
    
    assert session[0]["role"] == "system"
    assert session[1]["role"] == "user"
    assert session[2].get("tool_calls") is not None
    assert session[3]["role"] == "tool"
    assert session[3]["name"] == "query_events"
    assert session[4]["role"] == "assistant"
    assert session[4]["content"] == "You have 5 high risk events."

def test_tools():
    # Test reset_tracker tool
    result = reset_tracker()
    assert "Tracker has been reset successfully" in result
    
    # Test query_events tool
    result = query_events()
    assert isinstance(result, list)
