import sqlite3
import json
import os
from icsi.investigator.agent import Verifier

def main():
    # 1. Get a real event
    conn = sqlite3.connect('data/icsi_events.db')
    c = conn.cursor()
    c.execute("SELECT id, type, description FROM events WHERE type='WORKER_FALL' LIMIT 1")
    row = c.fetchone()
    if not row:
        print("NO FALL EVENT FOUND")
        return
        
    fall_id = row[0]
    fall_type = row[1]
    fall_desc = row[2]
    
    print(f"--- REAL EVENT DATA ---")
    print(f"ID: {fall_id}")
    print(f"TYPE: {fall_type}")
    print(f"DESC: {fall_desc}")
    print("-----------------------\n")
    
    # 2. Construct grounded paragraph
    grounded_para = f"The incident was detected as a {fall_type}. According to the event log, {fall_desc}. [{fall_id}]"
    
    # 3. Construct mixed paragraph (true fact + hallucination)
    mixed_para = f"The incident was a {fall_type}. However, this was likely caused by a massive oil spill and severe joint corrosion on the pipe nearby, which caused the worker to slip. [{fall_id}]"
    
    report_text = f"{grounded_para}\n\n{mixed_para}"
    
    print("--- RAW REPORT TO VERIFIER ---")
    print(report_text)
    print("------------------------------\n")
    
    # 4. Run verifier
    if "GROQ_API_KEY" not in os.environ:
        os.environ["GROQ_API_KEY"] = os.environ.get("GROQ_API_KEY", "")
    verifier = Verifier()
    original_verify = verifier._llm_verify_claim
    
    def debug_verify(claim, event_data):
        print(f"\n[DEBUG] Verifying claim: {claim[:50]}...")
        result = original_verify(claim, event_data)
        print(f"[DEBUG] Result from LLM (internal logic): {result}")
        return result
        
    verifier._llm_verify_claim = debug_verify
    
    verified_output = verifier.verify_report(report_text)
    
    print("--- VERIFIED OUTPUT ---")
    print(verified_output)
    print("-----------------------")

if __name__ == "__main__":
    main()
