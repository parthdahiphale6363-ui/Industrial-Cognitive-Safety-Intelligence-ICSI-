import json
from pydantic import ValidationError
from icsi.groq_service import query_groq
from icsi.rules.dsl import Rule

class CompilerError(Exception):
    pass

class RuleCompiler:
    def __init__(self):
        self.schema_str = json.dumps(Rule.schema(), indent=2)

    def compile(self, natural_language: str, retries: int = 2) -> Rule:
        prompt = f"""
        You are an expert compiler translating natural language safety rules into a strict JSON DSL.
        You must output ONLY valid JSON matching the following JSON Schema. Do not output any markdown formatting, backticks, or conversational text.
        
        SCHEMA:
        {self.schema_str}
        
        FEW-SHOT EXAMPLES:
        1. "Alert if a worker is within 2 meters of machinery for more than 3 seconds."
        {{
            "name": "worker_near_machinery",
            "description": "Worker is within 2 meters of machinery for 3+ seconds",
            "severity": "HIGH",
            "message": "Worker is too close to operating machinery!",
            "min_seconds": 3.0,
            "logic": {{
                "subject": "worker",
                "relation": {{
                    "type": "within_distance",
                    "target": "machinery",
                    "value": 2.0
                }}
            }}
        }}
        
        2. "If a worker falls down, raise a critical alert immediately."
        {{
            "name": "worker_fall",
            "description": "Worker has fallen down",
            "severity": "CRITICAL",
            "message": "Worker fall detected!",
            "min_seconds": 0.0,
            "logic": {{
                "subject": "worker",
                "state": "fallen"
            }}
        }}
        
        3. "Warning if worker is missing ppe."
        {{
            "name": "missing_ppe",
            "description": "Worker missing PPE",
            "severity": "MEDIUM",
            "message": "Worker is missing required PPE!",
            "min_seconds": 0.0,
            "logic": {{
                "subject": "worker",
                "state": "missing_ppe"
            }}
        }}
        
        Now, compile this rule:
        "{natural_language}"
        """
        
        error_history = ""
        for attempt in range(retries + 1):
            current_prompt = prompt
            if error_history:
                current_prompt += f"\n\nPREVIOUS ATTEMPT FAILED WITH ERRORS:\n{error_history}\nFix these errors and output valid JSON."
                
            resp = query_groq(current_prompt, system_prompt="You are a strict JSON rule compiler.", max_tokens=1000, model="qwen/qwen3.8-27b")
            print("DEBUG RESP:", resp)
            raw_output = resp.get("analysis", "")
            # Clean potential markdown
            clean_output = raw_output.replace("```json", "").replace("```", "").strip()
            
            try:
                # First check if it's valid JSON
                parsed_json = json.loads(clean_output)
                # Then validate against Pydantic model
                rule = Rule(**parsed_json)
                return rule
            except json.JSONDecodeError as e:
                error_history = f"Invalid JSON format: {str(e)}"
            except ValidationError as e:
                # Truncate and format the error to avoid bloat
                clean_errors = []
                for err in e.errors():
                    clean_errors.append(f"Field {err.get('loc', [])}: {err.get('msg', '')}")
                error_history = "Schema Validation Failed:\n" + "\n".join(clean_errors)
                
        raise CompilerError(f"Failed to compile rule after {retries} retries. Last errors:\n{error_history}\nRaw Output:\n{raw_output}")
