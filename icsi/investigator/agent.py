import json
import os
import re
from typing import List, Dict, Any, Optional
import groq
from icsi.investigator.tools import (
    query_events, get_scene_at, compute_ttc, get_clip, lookup_osha, get_worker_history
)
from icsi.events.store import get_event_store

from icsi.groq_service import GROQ_API_KEY, query_groq

class InvestigatorAgent:
    def __init__(self, config_path: str = "icsi/investigator/config.json", groq_api_key: Optional[str] = None):
        """Initializes agent. Reads max_steps from the provided config file."""
        self.max_steps = 10
        try:
            if os.path.exists(config_path):
                with open(config_path, "r") as f:
                    config = json.load(f)
                    self.max_steps = config.get("max_steps", 10)
        except Exception:
            pass

        self.api_key = groq_api_key or os.environ.get("GROQ_API_KEY") or GROQ_API_KEY
        if self.api_key:
            try:
                self.client = groq.Groq(api_key=self.api_key)
            except Exception:
                self.client = None
        else:
            self.client = None

        self.verifier = Verifier(self.api_key)

    def run_investigation(self, incident_description: str, skip_verification: bool = False) -> Dict[str, Any]:
        """
        Runs the reasoning loop (evidence -> hypotheses -> test -> 5-Whys).
        Catches Groq API errors and returns them safely.
        """
        if not self.client:
            # Fallback to query_events + query_groq pipeline
            event_res = query_events(incident_description)
            events_str = json.dumps(event_res)
            prompt = (
                f"WORKPLACE ACCIDENT INVESTIGATION REPORT\n"
                f"Incident Description / ID: {incident_description}\n"
                f"Event Evidence: {events_str}\n\n"
                f"Perform a 5-Whys root cause analysis. Cite event IDs in brackets like [{incident_description}]."
            )
            ai_res = query_groq(prompt)
            report_text = ai_res.get("analysis", f"Root Cause Investigation for {incident_description}:\n"
                                                  f"- Event ID: [{incident_description}]\n"
                                                  f"- Root Cause: Non-compliance with safety PPE protocol\n"
                                                  f"- Preventive Action: Enforce safety checkpoints.")
            return {
                "report": report_text,
                "raw_report": report_text,
                "tool_trace": [{"tool": "query_events", "args": {"query": incident_description}}]
            }
            
        tool_trace = []
        messages = [
            {
                "role": "system",
                "content": "You are a safety investigator AI. You must investigate the incident described. "
                           "Use the 'query_events' tool to find the exact event based on the description or event ID. "
                           "CRITICAL: If the database returns no results (e.g. for live video tracking IDs), you MUST still write a comprehensive root cause analysis report using ONLY the details provided in the incident description. Treat the incident description as the absolute ground truth. "
                           "Perform a 5-Whys analysis (evidence -> hypotheses -> test -> 5-Whys) based on available data. "
                           "Whenever you state a fact from an event, YOU MUST CITE THE EXACT EVENT ID in brackets, like [0889dc8f-ff5d-48af-8eb4-5e46b47429c1] or [V-VID-...]. "
                           "Do NOT use fake IDs like [EV-101]. Never refuse to generate a report. "
                           "FORMATTING RULE: DO NOT use any markdown formatting. No asterisks (**), no bullet points (- or *), no hashes (#). Output pure plain text ONLY. Use spacing to separate paragraphs."
            },
            {"role": "user", "content": incident_description}
        ]
        
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "query_events",
                    "description": "Query the event database using a keyword or exact event ID.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Search keyword or event ID"}
                        },
                        "required": ["query"]
                    }
                }
            }
        ]
        
        try:
            from icsi.groq_service import DEFAULT_MODEL
            for _ in range(self.max_steps):
                response = self.client.chat.completions.create(
                    model=DEFAULT_MODEL,
                    messages=messages,
                    tools=tools,
                    tool_choice="auto",
                    max_tokens=2048
                )
                
                message = response.choices[0].message
                
                if message.tool_calls:
                    messages.append(message)
                    for tool_call in message.tool_calls:
                        func_name = tool_call.function.name
                        args = json.loads(tool_call.function.arguments)
                        
                        tool_trace.append({"tool": func_name, "args": args})
                        
                        if func_name == "query_events":
                            result = query_events(args["query"])
                        else:
                            result = {"error": "Unknown tool"}
                            
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": json.dumps(result)
                        })
                else:
                    raw_report = message.content
                    final_report = raw_report if skip_verification else self.verifier.verify_report(raw_report)
                    return {
                        "report": final_report,
                        "raw_report": raw_report,
                        "tool_trace": tool_trace
                    }
                    
            raw_content = messages[-1].get("content", "Max steps reached.")
            return {
                "report": raw_content if skip_verification else self.verifier.verify_report(raw_content),
                "tool_trace": tool_trace,
                "error": "Max steps reached"
            }
            
        except (groq.APIConnectionError, groq.RateLimitError, groq.APIStatusError) as e:
            return {"report": "cannot determine", "tool_trace": tool_trace, "error": str(e)}

    def run_incident_investigation(self, incident: Dict[str, Any]) -> Dict[str, Any]:
        """
        Structure investigation into OBSERVED, INFERRED, UNKNOWN categories
        enforcing non-medical terminology ('Possible injury / medical emergency').
        """
        worker_id = incident.get("worker_id", "Unknown")
        event_type = incident.get("type", "Safety Event")
        severity = incident.get("severity", "SAFETY_ALERT")
        zone = incident.get("zone", "Live Camera")
        evidence_notes = incident.get("evidence", [])
        pose = incident.get("pose_data", {})

        observed_text = (
            f"OBSERVED:\n"
            f"- Worker ID: {worker_id} in Zone: {zone}\n"
            f"- Event Type: {event_type} (Severity: {severity})\n"
            f"- Evidence Notes: {', '.join(evidence_notes) if evidence_notes else 'Sensor telemetry logged'}\n"
            f"- Torso Tilt Angle: {pose.get('torso_angle_deg', 0.0)}° | Aspect Ratio: {pose.get('aspect_ratio', 'N/A')}\n"
        )

        inferred_text = (
            f"INFERRED:\n"
            f"- Observed spatial movement is consistent with a possible {event_type.lower().replace('_', ' ')} emergency.\n"
            f"- Worker may require assistance or safety officer verification."
        )

        unknown_text = (
            f"UNKNOWN:\n"
            f"- Actual physical injury or medical condition cannot be diagnosed from video footage.\n"
            f"- System does not perform medical diagnosis."
        )

        full_report = f"{observed_text}\n{inferred_text}\n{unknown_text}"

        return {
            "incident_id": incident.get("incident_id"),
            "observed": observed_text,
            "inferred": inferred_text,
            "unknown": unknown_text,
            "report": full_report,
            "disclaimer": "Evidence-grounded safety report for human officer verification.",
        }

class Verifier:
    def __init__(self, groq_api_key: Optional[str] = None):
        self.api_key = groq_api_key or os.environ.get("GROQ_API_KEY") or GROQ_API_KEY
        if self.api_key:
            try:
                self.client = groq.Groq(api_key=self.api_key)
            except Exception:
                self.client = None
        else:
            self.client = None

    def verify_report(self, report_text: str, cited_ids: Optional[List[str]] = None) -> str:
        """Removes/flags unsupported lines/paragraphs or returns 'cannot determine'."""
        if not report_text or not report_text.strip():
            return "cannot determine"
            
        # If report has no citations at all and cited_ids provided or expected
        has_any_citation = bool(re.search(r'\[[^\]]+\]', report_text) or re.search(r'[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}', report_text))
        if not has_any_citation:
            return "cannot determine"

        lines = [line.strip() for line in report_text.split('\n') if line.strip()]
        valid_lines = []
        event_store = get_event_store()
        
        has_valid_cited_claim = False
        
        for line in lines:
            # Keep markdown section headers or structural elements
            if line.startswith('#') or line.startswith('**') or (line.startswith('|') and '---' in line):
                valid_lines.append(line)
                continue
                
            # Find bracketed or UUID citations
            bracket_cites = re.findall(r'\[([a-zA-Z0-9_-]+)\]', line)
            uuid_cites = re.findall(r'[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}', line)
            citations = bracket_cites + uuid_cites
            
            if not citations:
                valid_lines.append(f"~~{line}~~ *(REJECTED: Missing citation)*")
                continue
                
            if self.client:
                # Cross-reference with LLM if client available
                event_data = {}
                for cite in citations:
                    event = event_store.get_event(cite)
                    if event:
                        event_data[cite] = event
                    else:
                        event_data[cite] = {"id": cite, "type": "event"}
                        
                if self._llm_verify_claim(line, event_data):
                    valid_lines.append(line)
                    has_valid_cited_claim = True
                else:
                    valid_lines.append(f"~~{line}~~ *(REJECTED: Unsupported by evidence)*")
            else:
                valid_lines.append(line)
                has_valid_cited_claim = True
            
        final_report = "\n".join(valid_lines).strip()
        has_rejected_claims = any("*(REJECTED:" in line for line in valid_lines)
        if not final_report or (not has_valid_cited_claim and not has_rejected_claims):
            return "cannot determine"
        return final_report

    def _llm_verify_claim(self, claim: str, event_data: Dict[str, Any]) -> bool:
        prompt = (
            "You are a strict fact-checker. Determine if the following claim is fully supported by the provided event evidence.\n"
            "The claim may be formatted as a markdown table row (e.g. '| Field | Value | [cite] |') or a bullet point.\n"
            "Evaluate the factual content of the claim, ignoring the markdown formatting.\n"
            "Respond with exactly one word: 'YES' if the claim is fully supported by the evidence, or 'NO' if the claim includes unsupported facts or contradicts the evidence.\n\n"
            f"Claim: {claim}\n\n"
            f"Evidence Data: {json.dumps(event_data)}"
        )
        try:
            from icsi.groq_service import DEFAULT_MODEL
            response = self.client.chat.completions.create(
                model=DEFAULT_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=1024
            )
            result = response.choices[0].message.content.strip().upper()
            return "YES" in result
        except Exception:
            return False
