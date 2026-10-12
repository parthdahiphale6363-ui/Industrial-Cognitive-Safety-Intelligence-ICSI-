"""
icsi/assistant/router.py — FastAPI router for the Groq Interactive Assistant.
"""
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from icsi.groq_service import chat_stream

assistant_router = APIRouter()

class ChatRequest(BaseModel):
    session_id: str = "default"
    message: str
    history: list = []

@assistant_router.post("/assistant/chat")
async def chat(req: ChatRequest):
    """
    Streams the assistant's response to the client.
    Expects Server-Sent Events (SSE) format on the client side.
    """
    return StreamingResponse(
        chat_stream(req.session_id, req.message), 
        media_type="text/event-stream"
    )
