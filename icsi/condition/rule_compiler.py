import os

import groq

from icsi.groq_service import REASONING_MODEL

def generate_python_ast(rule_text: str) -> str:
    """
    Takes a natural language safety rule and compiles it into 
    executable Python AST representation (or Python code string)
    using a Groq text model (icsi.groq_service.REASONING_MODEL).

    Raises RuntimeError when the key is missing or the model call fails, so callers can
    report a real error instead of returning an error message as "code".
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured.")
    
    client = groq.Groq(api_key=api_key)
    
    prompt = f"""
You are an expert compiler that translates plain English safety rules into raw Python tracking code.
The rule is: "{rule_text}"

You must output ONLY valid Python code. No markdown formatting, no backticks, no explanations.
The code should assume variables like `worker_bbox`, `torso_angle`, `equipment_zone` are available.

Example output:
if torso_angle > 45:
    return "FALL_RISK"
elif not has_hardhat and in_construction_zone:
    return "PPE_VIOLATION"
else:
    return "SAFE"
"""
    try:
        response = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=REASONING_MODEL,
            temperature=0.0
        )
        code = response.choices[0].message.content.strip()
        # Clean up possible markdown code blocks if the LLM ignores instructions
        if code.startswith("```python"):
            code = code[9:]
        if code.startswith("```"):
            code = code[3:]
        if code.endswith("```"):
            code = code[:-3]
            
        return code.strip()
    except Exception as e:
        raise RuntimeError(f"Rule compilation failed: {e}") from e
