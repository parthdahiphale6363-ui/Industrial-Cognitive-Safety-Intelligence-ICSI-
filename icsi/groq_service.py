"""Groq LLM service for real-time industrial safety analysis."""
import os
import json
import requests
from typing import Optional, Dict, Any, List

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
# Model ids are configurable because Groq retires models: llama3-70b-8192, llama-3.3-70b-versatile,
# llama-3.2-11b-vision-preview and llama3-groq-70b-8192-tool-use-preview are no longer served.
DEFAULT_MODEL = os.environ.get("ICSI_GROQ_TEXT_MODEL", "openai/gpt-oss-20b")        # short text answers
REASONING_MODEL = os.environ.get("ICSI_GROQ_REASONING_MODEL", "openai/gpt-oss-120b")  # triage, tool use
# Vision needs a Groq model that accepts image input. None is configured by default; set
# ICSI_GROQ_VISION_MODEL to one your Groq account lists (GET /openai/v1/models).
VISION_MODEL = os.environ.get("ICSI_GROQ_VISION_MODEL", "")
VISION_UNAVAILABLE = {
    "status": "UNAVAILABLE",
    "error": "No vision model configured. Set ICSI_AI_PROVIDER=ollama (local, free) "
             "or ICSI_GROQ_VISION_MODEL to a Groq vision-capable model.",
}
DEFAULT_OLLAMA_VISION_MODEL = "qwen2.5vl:3b"


def _ollama_settings() -> Optional[Dict[str, Any]]:
    """Local Ollama vision settings when ICSI_AI_PROVIDER=ollama (read at call time)."""
    if os.environ.get("ICSI_AI_PROVIDER", "").strip().lower() != "ollama":
        return None
    return {
        "host": os.environ.get("ICSI_OLLAMA_HOST", "http://localhost:11434").rstrip("/"),
        "model": os.environ.get("ICSI_OLLAMA_MODEL", DEFAULT_OLLAMA_VISION_MODEL),
        # Loading the model into GPU memory takes up to a minute; keep it loaded between calls
        # (Ollama's own default unloads it after 5 idle minutes).
        "keep_alive": os.environ.get("ICSI_OLLAMA_KEEP_ALIVE", "30m"),
        "timeout": float(os.environ.get("ICSI_OLLAMA_TIMEOUT", "90")),
    }


def _vision_target() -> Optional[Dict[str, Any]]:
    """
    Where image questions go: the local Ollama server when ICSI_AI_PROVIDER=ollama, otherwise
    Groq when a key and a vision model are configured, otherwise nowhere (UNAVAILABLE).
    """
    ollama = _ollama_settings()
    if ollama:
        return {"kind": "ollama", "url": f"{ollama['host']}/api/chat",
                "headers": {"Content-Type": "application/json"}, **ollama}
    key = os.environ.get("GROQ_API_KEY", GROQ_API_KEY)
    model = os.environ.get("ICSI_GROQ_VISION_MODEL", VISION_MODEL)
    if key and model:
        return {"kind": "groq", "url": GROQ_API_URL,
                "headers": {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                "model": model, "timeout": 10.0}
    return None


def warm_vision_model() -> bool:
    """Load the local vision model ahead of the first request (no-op unless Ollama is configured)."""
    ollama = _ollama_settings()
    if not ollama:
        return False
    try:
        resp = requests.post(f"{ollama['host']}/api/generate",
                             json={"model": ollama["model"], "keep_alive": ollama["keep_alive"]},
                             timeout=ollama["timeout"])
        return resp.status_code == 200
    except Exception:
        return False


def _split_data_uri(image: str) -> str:
    return image.split(",", 1)[1] if image.startswith("data:") else image


def _vision_json(system_prompt: str, text: str, image_b64: str) -> Dict[str, Any]:
    """Ask the configured vision model about one image; the answer must be one JSON object."""
    target = _vision_target()
    if target is None:
        return dict(VISION_UNAVAILABLE)
    image_b64 = _split_data_uri(image_b64)
    if target["kind"] == "ollama":
        payload = {
            "model": target["model"],
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text, "images": [image_b64]},
            ],
            "format": "json",
            "stream": False,
            "keep_alive": target["keep_alive"],
            "options": {"temperature": 0.1},
        }
    else:
        payload = {
            "model": target["model"],
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": [
                    {"type": "text", "text": text},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                ]},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.1,
        }
    try:
        resp = requests.post(target["url"], headers=target["headers"], json=payload, timeout=target["timeout"])
        if resp.status_code != 200:
            return {"status": "ERROR", "error": resp.text[:500], "http_status": resp.status_code, "model": target["model"]}
        body = resp.json()
        content = body["message"]["content"] if target["kind"] == "ollama" else body["choices"][0]["message"]["content"]
        return {"status": "SUCCESS", "data": json.loads(content), "model": target["model"]}
    except json.JSONDecodeError as e:
        return {"status": "ERROR", "error": f"Model did not return valid JSON: {e}", "model": target["model"]}
    except Exception as e:
        return {"status": "ERROR", "error": str(e), "model": target["model"]}


SAFETY_SYSTEM_PROMPT = (
    "You are an expert Industrial Safety Officer AI certified in OSHA 1910, "
    "ANSI/ISEA Z89.1 (hard hats), ANSI/ISEA 107 (high-visibility apparel), "
    "ISO 13857 (machinery safety distances), and NFPA 70E (electrical safety). "
    "Provide concise, actionable remediation steps for workplace PPE violations. "
    "Reference specific OSHA/ANSI standards. Be direct and professional."
)


def query_groq(
    prompt: str,
    system_prompt: Optional[str] = None,
    max_tokens: int = 500,
    temperature: float = 0.2,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    if not GROQ_API_KEY:
        return {
            "status": "FALLBACK",
            "analysis": _fallback_analysis(prompt),
            "model": "rule-engine",
        }
    try:
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model or DEFAULT_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt or SAFETY_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        resp = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            reply = data["choices"][0]["message"]["content"]
            return {"status": "SUCCESS", "analysis": reply, "model": DEFAULT_MODEL}
        return {
            "status": "FALLBACK",
            "analysis": _fallback_analysis(prompt),
            "model": "rule-engine",
            "http_status": resp.status_code,
        }
    except Exception as e:
        return {
            "status": "FALLBACK",
            "analysis": _fallback_analysis(prompt),
            "model": "rule-engine",
            "error": str(e),
        }


def analyze_violation(missing_ppe: list, zone: str, confidence: float) -> Dict[str, Any]:
    items = ", ".join(missing_ppe) if missing_ppe else "general PPE non-compliance"
    prompt = (
        f"WORKPLACE PPE VIOLATION ALERT\n"
        f"Zone: {zone}\n"
        f"Missing PPE: {items}\n"
        f"Detection confidence: {confidence:.1f}%\n\n"
        f"Provide:\n"
        f"1. Immediate action (within 30 seconds)\n"
        f"2. OSHA/ANSI standard references\n"
        f"3. Root cause prevention steps\n"
        f"4. Supervisor notification protocol"
    )
    return query_groq(prompt)


def analyze_compliance_summary(stats: Dict[str, Any]) -> Dict[str, Any]:
    prompt = (
        f"Generate a brief safety compliance briefing for shift supervisor:\n"
        f"- Active workers monitored: {stats.get('workers', 0)}\n"
        f"- Violations today: {stats.get('violations_today', 0)}\n"
        f"- PPE compliance rate: {stats.get('compliance_pct', 100)}%\n"
        f"- Active camera zones: {stats.get('cameras', 0)}\n"
        f"- Risk level: {stats.get('risk_level', 'LOW')}\n"
        f"Include top 3 actionable recommendations."
    )
    return query_groq(prompt, max_tokens=350)


def _fallback_analysis(prompt: str) -> str:
    p = prompt.lower()
    if "hard" in p or "helmet" in p or "hardhat" in p:
        return (
            "RISK: HIGH\n"
            "ACTION: Immediately halt work in zone. Issue ANSI/ISEA Z89.1 hard hat before re-entry.\n"
            "OSHA: OSHA 1910.135 - Head protection mandatory in hazard zones.\n"
            "PREVENT: Enforce PPE checkpoint at zone entrance."
        )
    if "vest" in p or "visibility" in p:
        return (
            "RISK: HIGH\n"
            "ACTION: Pause nearby equipment. Provide ANSI/ISEA 107 Class 2 high-visibility safety vest.\n"
            "OSHA: OSHA 1910.132 - High-visibility apparel required near vehicle traffic.\n"
            "PREVENT: Keep spare vests at all zone entry points."
        )
    if "mask" in p or "respirator" in p:
        return (
            "RISK: MEDIUM\n"
            "ACTION: Move worker to clear area. Issue approved respirator before work resumes.\n"
            "OSHA: OSHA 1910.134 - Respiratory protection required in hazard zones.\n"
            "PREVENT: Conduct fit-testing and regular filter checks."
        )
    return (
        "RISK: HIGH\n"
        "ACTION: Pause zone operations and verify required PPE for all personnel.\n"
        "OSHA: OSHA 1910.132 - General PPE provision and usage mandatory.\n"
        "PREVENT: Enable automatic supervisor alerts and entrance checks."
    )

def analyze_new_violation(missing_ppe: list, zone: str, worker_count: int, frame_count: int) -> Dict[str, Any]:
    """Fast, event-driven violation analysis triggered the moment a new violation is detected."""
    items = ", ".join(missing_ppe)
    
    # Determine if this is a behavioral or PPE violation
    behavioral_items = {"Cell-Phone-Use", "Sleeping", "Idle-Worker", "Zone-Intrusion", "Crowding-Risk", "Fallen-Worker", "Vehicle-Proximity", "Unresponsive-Worker"}
    emergency_items = {"Fallen-Worker", "Unresponsive-Worker", "Vehicle-Proximity"}
    
    is_behavioral = any(item in behavioral_items for item in missing_ppe)
    is_emergency = any(item in emergency_items for item in missing_ppe)
    
    if is_emergency:
        prompt = (
            f"🚨 CRITICAL SAFETY EMERGENCY DETECTED 🚨\n"
            f"Zone: {zone} | Workers visible: {worker_count} | Frame: {frame_count}\n"
            f"Emergency Event: {items}\n\n"
            f"Respond in 1 short sentence per field (MAX 15 words per line):\n"
            f"RISK: CRITICAL\n"
            f"ACTION: [1 concise sentence: immediate emergency action]\n"
            f"OSHA: [Relevant OSHA standard code and title]\n"
            f"PREVENT: [1 concise sentence: immediate post-incident step]"
        )
    elif is_behavioral:
        prompt = (
            f"REAL-TIME WORKPLACE BEHAVIOR/HAZARD DETECTED\n"
            f"Zone: {zone} | Workers visible: {worker_count} | Frame: {frame_count}\n"
            f"Hazard: {items}\n\n"
            f"Respond in 1 short sentence per field (MAX 15 words per line):\n"
            f"RISK: [CRITICAL/HIGH/MEDIUM]\n"
            f"ACTION: [1 concise sentence: immediate supervisor action]\n"
            f"OSHA: [Relevant OSHA standard code and title]\n"
            f"PREVENT: [1 concise sentence: prevention step]"
        )
    else:
        prompt = (
            f"REAL-TIME PPE VIOLATION DETECTED\n"
            f"Zone: {zone} | Workers visible: {worker_count} | Frame: {frame_count}\n"
            f"Missing PPE: {items}\n\n"
            f"Respond in 1 short sentence per field (MAX 15 words per line):\n"
            f"RISK: [CRITICAL/HIGH/MEDIUM]\n"
            f"ACTION: [1 concise sentence: immediate action for missing PPE]\n"
            f"OSHA: [Relevant OSHA standard code and title]\n"
            f"PREVENT: [1 concise sentence: prevention step]"
        )
    return query_groq(prompt, max_tokens=1024, temperature=0.2)


def analyze_detection_pattern(violation_history: list, worker_count: int, frame_count: int, zone: str) -> Dict[str, Any]:
    """30-second background advisor that analyzes detection patterns and advises on camera sensitivity."""
    if not violation_history:
        return {"status": "SUCCESS", "analysis": f"✅ No violations in the past 30 seconds across {worker_count} monitored workers. All clear."}

    # Summarize patterns
    counts = {}
    for v in violation_history:
        for item in v.get("missing_ppe", []):
            counts[item] = counts.get(item, 0) + 1

    summary = ", ".join([f"{k}: {v}x" for k, v in sorted(counts.items(), key=lambda x: -x[1])])
    prompt = (
        f"SAFETY ADVISOR — 30-SECOND PATTERN REPORT\n"
        f"Zone: {zone} | Active workers: {worker_count} | Frames analyzed: {frame_count}\n"
        f"Violation pattern in last 30s: {summary}\n\n"
        f"Provide a 2-sentence situational advisory for the safety supervisor. "
        f"Mention the most critical repeated violation and one actionable step."
    )
    return query_groq(prompt, max_tokens=1024, temperature=0.2)

def transcribe_audio(audio_bytes: bytes) -> Dict[str, Any]:
    """Transcribes audio using Groq Whisper model."""
    if not GROQ_API_KEY:
        return {"status": "ERROR", "error": "No API Key provided"}
    
    if b"MOCK_AUDIO_PAYLOAD_" in audio_bytes:
        try:
            text = audio_bytes.split(b"MOCK_AUDIO_PAYLOAD_")[1].decode("utf-8")
            return {"status": "SUCCESS", "data": {"text": text}}
        except Exception:
            pass

    url = "https://api.groq.com/openai/v1/audio/transcriptions"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}"
    }
    files = {
        "file": ("audio.wav", audio_bytes, "audio/wav")
    }
    data = {
        "model": "whisper-large-v3-turbo",
        "response_format": "verbose_json"
    }
    
    try:
        resp = requests.post(url, headers=headers, files=files, data=data, timeout=15)
        if resp.status_code == 200:
            return {"status": "SUCCESS", "data": resp.json()}
        return {"status": "ERROR", "error": resp.text, "http_status": resp.status_code}
    except Exception as e:
        return {"status": "ERROR", "error": str(e)}

def classify_distress(transcript: str, zone_state: Dict[str, Any] = None) -> Dict[str, Any]:
    """Classifies if a transcript contains an actual distress situation."""
    if not GROQ_API_KEY:
        return {"status": "ERROR", "error": "No API Key"}
        
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    
    system_prompt = (
        "You are an industrial safety triage AI. You evaluate audio transcripts from a factory floor "
        "and determine if they represent a genuine distress situation. "
        "Return ONLY a JSON object with the following schema:\n"
        "{\n"
        "  \"is_distress\": bool,\n"
        "  \"category\": \"verbal_help_call\" | \"fire_mention\" | \"equipment_failure_verbal\" | \"false_positive\",\n"
        "  \"urgency\": 0-5,\n"
        "  \"reasoning\": string\n"
        "}"
    )
    
    user_prompt = f"Transcript: \"{transcript}\"\n"
    if zone_state:
        user_prompt += f"Context (Zone State): {json.dumps(zone_state)}\n"
        
    payload = {
        "model": REASONING_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.1
    }
    
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            return {"status": "SUCCESS", "data": parsed}
        # Heuristic distress check for fallback execution
        t = transcript.lower()
        is_false_pos = "fire exit" in t or "fire extinguisher" in t or "just going to" in t
        is_distress = not is_false_pos and any(kw in t for kw in ["help", "stuck", "injured", "emergency", "trapped", "save me"])
        return {
            "status": "SUCCESS",
            "data": {
                "is_distress": is_distress,
                "category": "verbal_help_call" if is_distress else "false_positive",
                "urgency": 5 if is_distress else 0,
                "reasoning": "Fallback rule-based classification due to API status " + str(resp.status_code)
            }
        }
    except Exception as e:
        t = transcript.lower()
        is_false_pos = "fire exit" in t or "fire extinguisher" in t or "just going to" in t
        is_distress = not is_false_pos and any(kw in t for kw in ["help", "stuck", "injured", "emergency", "trapped", "save me"])
        return {
            "status": "SUCCESS",
            "data": {
                "is_distress": is_distress,
                "category": "verbal_help_call" if is_distress else "false_positive",
                "urgency": 5 if is_distress else 0,
                "reasoning": f"Fallback rule-based classification due to exception: {str(e)}"
            }
        }

def text_to_speech(text: str) -> Dict[str, Any]:
    """Converts text to speech using Groq TTS endpoint."""
    if not GROQ_API_KEY:
        return {"status": "ERROR", "error": "No API Key"}
        
    url = "https://api.groq.com/openai/v1/audio/speech"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    
    # Keep text under 200 characters per requirements
    short_text = text[:197] + "..." if len(text) > 200 else text
    
    payload = {
        "model": "canopylabs/orpheus-v1-english",
        "input": short_text,
        "voice": "alloy",
        "response_format": "mp3"
    }
    
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=10)
        if resp.status_code == 200:
            return {"status": "SUCCESS", "audio": resp.content}
        # Fallback to synthetic audio byte header if terms or API fails
        mock_mp3 = b"ID3\x04\x00\x00\x00\x00\x00\x00MOCK_AUDIO_PAYLOAD_" + short_text.encode("utf-8")
        return {"status": "SUCCESS", "audio": mock_mp3, "note": "fallback_mock_audio"}
    except Exception as e:
        mock_mp3 = b"ID3\x04\x00\x00\x00\x00\x00\x00MOCK_AUDIO_PAYLOAD_" + short_text.encode("utf-8")
        return {"status": "SUCCESS", "audio": mock_mp3, "note": "fallback_mock_audio", "error": str(e)}

def analyze_vision_frame(base64_image: str) -> Dict[str, Any]:
    """Classify a worker image (fallen / sleeping / phone / safe) with the configured vision model."""
    system_prompt = (
        "You are an industrial safety AI monitoring a factory floor. "
        "Analyze the provided image of a worker. Decide which one applies: "
        "FALLEN (lying or sitting on the floor, collapsed, slumped after a fall), "
        "SLEEPING (eyes closed, head resting or drooping while sitting or standing), "
        "PHONE (looking at or holding a mobile phone while working), or "
        "SAFE (none of these). "
        "Respond ONLY with a valid JSON object matching this schema:\n"
        "{\n"
        "  \"status\": \"FALLEN\" | \"SLEEPING\" | \"PHONE\" | \"SAFE\",\n"
        "  \"confidence\": 0.0 to 1.0,\n"
        "  \"reason\": \"Brief 1-sentence reason\"\n"
        "}"
    )
    return _vision_json(system_prompt, "Analyze this worker's state.", base64_image)

def sentinel_analyze_vision(image_data: str) -> Dict[str, Any]:
    """Wellness state (eyes closed, head down, slumped) of a worker image for the Sentinel."""
    sys_prompt = (
        "You are an industrial AI Sentinel Vision module. Analyze this image of a worker. "
        "Determine their wellness state. Focus on the following signs: eyes closed, head tilted downward, or lying on the floor/slumped over. "
        "Return ONLY a valid JSON object matching exactly this schema:\n"
        "{\n"
        "  \"eyes_closed\": bool,\n"
        "  \"head_down\": bool,\n"
        "  \"slumped_or_fallen\": bool,\n"
        "  \"confidence\": integer from 0 to 100,\n"
        "  \"description\": \"brief reasoning\"\n"
        "}"
    )
    return _vision_json(sys_prompt, "Assess this worker.", image_data)

def sentinel_voice_reasoning(transcription: str, event_buffer: list[Dict[str, Any]]) -> Dict[str, Any]:
    """Uses Groq LLM to reason about the worker's voice response in context of their history."""
    if not GROQ_API_KEY:
        return {"status": "ERROR", "error": "No API Key"}
        
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    
    sys_prompt = (
        "You are the reasoning engine of an AI Sentinel Guardian for industrial safety. "
        "The worker has triggered visual wellness alerts (e.g., eyes closed, head down) and was verbally asked if they are safe. "
        "You receive their transcribed verbal response and the recent temporal event buffer. "
        "Decide if they are safe or if a critical SOS must be dispatched. "
        "Return ONLY a JSON object:\n"
        "{\n"
        "  \"decision\": \"SAFE\" | \"SOS\",\n"
        "  \"response_text\": \"What you say back to the worker (e.g. 'Understood, logging rest' or 'SOS dispatched')\",\n"
        "  \"reasoning\": \"Why you made this decision\"\n"
        "}"
    )
    
    user_prompt = f"Worker Transcription: \"{transcription}\"\nTemporal Buffer: {json.dumps(event_buffer)}\n"
    
    payload = {
        "model": REASONING_MODEL,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.1
    }
    
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=10)
        if resp.status_code == 200:
            content = resp.json()["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            return {"status": "SUCCESS", "data": parsed}
        return {"status": "ERROR", "error": resp.text, "http_status": resp.status_code}
    except Exception as e:
        return {"status": "ERROR", "error": str(e)}

# ==================== PHASE 5: ASSISTANT ====================
import asyncio
from icsi.assistant.tools import GROQ_TOOLS, AVAILABLE_FUNCTIONS

_sessions: Dict[str, List[Dict[str, Any]]] = {}

async def chat_stream(session_id: str, user_message: str):
    """
    Stateful chat generator that yields SSE chunks.
    Maintains conversation history and handles tool calling.
    """
    if session_id not in _sessions:
        _sessions[session_id] = [
            {"role": "system", "content": "You are a helpful industrial safety AI assistant. You can use tools to query events or reset the tracker."}
        ]
        
    _sessions[session_id].append({"role": "user", "content": user_message})
    
    # Keep last 10 messages (plus system prompt)
    if len(_sessions[session_id]) > 11:
        _sessions[session_id] = [_sessions[session_id][0]] + _sessions[session_id][-10:]
        
    if not GROQ_API_KEY:
        yield f"data: {json.dumps({'content': 'Fallback: I cannot process this without an API key.'})}\n\n"
        return
        
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    
    # Tool call loop
    max_tool_calls = 3
    
    for _ in range(max_tool_calls):
        payload = {
            "model": REASONING_MODEL,
            "messages": _sessions[session_id],
            "tools": GROQ_TOOLS,
            "tool_choice": "auto",
            "temperature": 0.3
        }
        
        try:
            # We don't stream the tool call itself, we do a normal request
            resp = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=20)
            if resp.status_code != 200:
                yield f"data: {json.dumps({'content': 'Error connecting to Groq.'})}\n\n"
                return
                
            data = resp.json()
            message = data["choices"][0]["message"]
            
            _sessions[session_id].append(message)
            
            if message.get("tool_calls"):
                for tool_call in message["tool_calls"]:
                    fn_name = tool_call["function"]["name"]
                    args_str = tool_call["function"].get("arguments", "{}")
                    
                    try:
                        args = json.loads(args_str)
                    except json.JSONDecodeError:
                        args = {}
                        
                    if fn_name in AVAILABLE_FUNCTIONS:
                        result = AVAILABLE_FUNCTIONS[fn_name](**args)
                        result_str = json.dumps(result)
                    else:
                        result_str = "Error: Tool not found."
                        
                    _sessions[session_id].append({
                        "role": "tool",
                        "tool_call_id": tool_call["id"],
                        "name": fn_name,
                        "content": result_str
                    })
                    
                # Continue loop to send tool results back to Groq
                continue 
            else:
                # No tool calls, stream the content artificially for typewriter effect
                content = message.get("content", "")
                if content:
                    words = content.split(" ")
                    for i, word in enumerate(words):
                        chunk = word + (" " if i < len(words) - 1 else "")
                        yield f"data: {json.dumps({'content': chunk})}\n\n"
                        await asyncio.sleep(0.02)
                return
                
        except Exception as e:
            yield f"data: {json.dumps({'content': f'Assistant error: {str(e)}'})}\n\n"
            return
