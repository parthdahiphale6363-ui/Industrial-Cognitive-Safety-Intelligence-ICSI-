"""
icsi/ai_layer/providers.py — Vision LLM Provider Abstraction.

Supports:
- NoneProvider (safe fallback / testing)
- GroqProvider (Groq vision API via requests/HTTP)
- OllamaProvider (local HTTP endpoint)

All calls enforce strict timeouts and return dict structures.
"""
from abc import ABC, abstractmethod
import json
import logging
import os
from typing import Any, Dict, List, Optional
import urllib.request
import urllib.error

logger = logging.getLogger("icsi.ai_layer.providers")


class VisionProvider(ABC):
    """Abstract base class for incident vision description & verification providers."""

    @abstractmethod
    def describe(
        self,
        keyframes: List[Any],
        facts: Dict[str, Any],
        prompt: str,
        timeout: float = 8.0,
    ) -> Dict[str, Any]:
        """
        Send keyframes and facts to the vision model and return structured assessment.
        Must never raise exceptions; returns graceful fallback on error.
        """
        pass


class NoneProvider(VisionProvider):
    """Default no-op provider for offline or unconfigured environments."""

    def describe(
        self,
        keyframes: List[Any],
        facts: Dict[str, Any],
        prompt: str,
        timeout: float = 8.0,
    ) -> Dict[str, Any]:
        return {
            "verdict": "uncertain",
            "activity": facts.get("activity_label", "unknown"),
            "ppe_visible": [],
            "confidence": 0.0,
            "reason": "NoneProvider active (no AI model called)",
            "model": "none",
            "prompt_version": "v1.0",
        }


class GroqProvider(VisionProvider):
    """Groq Vision provider using existing GROQ_API_KEY."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.api_key = api_key or os.environ.get("GROQ_API_KEY", "")
        # ICSI_GROQ_VISION_MODEL (ICSI_GROQ_MODEL kept for older .env files). No default:
        # Groq retired llama-3.2-11b-vision-preview and lists no replacement vision model.
        self.model = model or os.environ.get("ICSI_GROQ_VISION_MODEL") or os.environ.get("ICSI_GROQ_MODEL", "")
        self.endpoint = "https://api.groq.com/openai/v1/chat/completions"

    def describe(
        self,
        keyframes: List[Any],
        facts: Dict[str, Any],
        prompt: str,
        timeout: float = 8.0,
    ) -> Dict[str, Any]:
        if not self.api_key:
            return {
                "verdict": "uncertain",
                "activity": "unknown",
                "ppe_visible": [],
                "confidence": 0.0,
                "reason": "GROQ_API_KEY not configured",
                "model": self.model,
                "prompt_version": "v1.0",
            }
        if not self.model:
            return {
                "verdict": "uncertain",
                "activity": "unknown",
                "ppe_visible": [],
                "confidence": 0.0,
                "reason": "No Groq vision model configured (set ICSI_GROQ_VISION_MODEL)",
                "model": "",
                "prompt_version": "v1.0",
            }

        try:
            content_parts = [
                {"type": "text", "text": f"Measured facts: {json.dumps(facts)}\nPrompt: {prompt}"}
            ]
            for kf in keyframes[:3]:
                if isinstance(kf, str) and kf.startswith("data:image"):
                    content_parts.append({"type": "image_url", "image_url": {"url": kf}})
                elif isinstance(kf, str) and len(kf) > 50:
                    content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{kf}"}})

            payload = {
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a workplace safety vision auditor. Output ONLY valid JSON matching the requested schema.",
                    },
                    {"role": "user", "content": content_parts},
                ],
                "temperature": 0.1,
                "max_tokens": 300,
                "response_format": {"type": "json_object"},
            }

            req = urllib.request.Request(
                self.endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                choice = data["choices"][0]["message"]["content"]
                parsed = json.loads(choice)
                parsed["model"] = self.model
                parsed["prompt_version"] = "v1.0"
                return parsed

        except Exception as e:
            logger.warning(f"GroqProvider request failed: {e}")
            return {
                "verdict": "uncertain",
                "activity": "unknown",
                "ppe_visible": [],
                "confidence": 0.0,
                "reason": f"Groq call failed: {str(e)[:100]}",
                "model": self.model,
                "prompt_version": "v1.0",
            }


class OllamaProvider(VisionProvider):
    """Local Ollama vision provider."""

    def __init__(self, host: Optional[str] = None, model: Optional[str] = None):
        self.host = (host or os.environ.get("ICSI_OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.model = model or os.environ.get("ICSI_OLLAMA_MODEL", "qwen2.5vl:3b")

    def describe(
        self,
        keyframes: List[Any],
        facts: Dict[str, Any],
        prompt: str,
        timeout: float = 8.0,
    ) -> Dict[str, Any]:
        endpoint = f"{self.host}/api/generate"
        try:
            images = []
            for kf in keyframes[:2]:
                if isinstance(kf, str):
                    # strip data URI prefix if present
                    b64 = kf.split(",")[-1] if "," in kf else kf
                    images.append(b64)

            payload = {
                "model": self.model,
                "prompt": f"Facts: {json.dumps(facts)}\n{prompt}\nOutput strict JSON only.",
                "images": images,
                "format": "json",
                "stream": False,
            }

            req = urllib.request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                parsed = json.loads(data.get("response", "{}"))
                parsed["model"] = self.model
                parsed["prompt_version"] = "v1.0"
                return parsed

        except Exception as e:
            logger.warning(f"OllamaProvider request failed: {e}")
            return {
                "verdict": "uncertain",
                "activity": "unknown",
                "ppe_visible": [],
                "confidence": 0.0,
                "reason": f"Ollama call failed: {str(e)[:100]}",
                "model": self.model,
                "prompt_version": "v1.0",
            }


def get_vision_provider(provider_name: Optional[str] = None) -> VisionProvider:
    """Factory to retrieve configured vision provider."""
    name = (provider_name or os.environ.get("ICSI_AI_PROVIDER", "none")).strip().lower()
    if name == "groq":
        return GroqProvider()
    elif name == "ollama":
        return OllamaProvider()
    return NoneProvider()

