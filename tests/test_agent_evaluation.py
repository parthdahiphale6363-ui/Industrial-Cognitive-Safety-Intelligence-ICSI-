import json
import os
import pytest
from dotenv import load_dotenv
load_dotenv()
from icsi.investigator.agent import InvestigatorAgent, Verifier

@pytest.mark.skip(reason="Requires live Groq API key and initialized ground truth event DB")
def test_agent_evaluation_on_gt():
    gt_path = os.path.join("tests", "data", "incidents_gt.json")
    assert os.path.exists(gt_path), "Ground truth file missing"
    
    with open(gt_path, "r") as f:
        data = json.load(f)
        
    # Relies on GROQ_API_KEY environment variable
    agent = InvestigatorAgent()
    verifier = Verifier()
    
    for incident in data["incidents"]:
        vid = incident["video_file"]
        event_id = incident["event_id"]
        keywords = incident["root_cause_keywords"]
        
        print(f"\n--- Investigating {vid} ---")
        prompt = f"Investigate the incident with event ID {event_id} from {vid}. Mention the root cause keywords and cite the event ID in brackets."
        
        result = agent.run_investigation(prompt)
        report = result.get("report", "")
        print(f"RAW REPORT:\n{report.encode('ascii', 'ignore').decode('ascii')}\n")
        
        # Check tools were called
        tool_trace = result.get("tool_trace", [])
        assert len(tool_trace) > 0, f"Agent did not call any tools for {vid}"
        
        # Verify
        verified = verifier.verify_report(report, [event_id])
        print(f"VERIFIED REPORT:\n{verified.encode('ascii', 'ignore').decode('ascii')}\n")
        
        if verified == "cannot determine":
            if incident.get("expect_sparse", False):
                print(f"Agent returned 'cannot determine' for {vid} as expected due to sparse evidence.")
            else:
                pytest.fail(f"Agent unexpectedly returned 'cannot determine' for {vid}. The DB must be missing the event or evidence is insufficient.")
        else:
            assert event_id in verified, f"Failed to cite exact event ID {event_id} in {vid}"
            
            # Check keywords
            found_kw = [kw for kw in keywords if kw.lower() in verified.lower()]
            assert len(found_kw) > 0, f"Failed to include any root cause keywords ({keywords}) in {vid}"
