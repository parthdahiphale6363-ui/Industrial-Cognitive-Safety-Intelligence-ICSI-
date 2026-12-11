from fastapi import APIRouter, Body, Depends, HTTPException, Query
from typing import Dict, Any
import json

from icsi.rules.dsl import Rule
from icsi.rules.compiler import RuleCompiler
from icsi.rules.backtest import Backtester
from icsi.security import require_admin

rules_router = APIRouter(tags=["Safety Rules"])
compiler = RuleCompiler()
backtester = Backtester()

# In-memory store for activated rules in prototype
ACTIVE_RULES = []

@rules_router.post("/rules/compile")
def compile_rule(natural_language: str = Body(..., embed=True)):
    try:
        rule = compiler.compile(natural_language)
        return {"status": "SUCCESS", "rule_json": json.loads(rule.model_dump_json())}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@rules_router.post("/rules/backtest")
def backtest_rule(rule_json: Dict[str, Any] = Body(...), data_type: str = Query("real")):
    try:
        rule = Rule(**rule_json)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid rule JSON: {str(e)}")
        
    if data_type == "real":
        # Fallback to incidents_gt.json if exist
        res = backtester.backtest_real(rule)
    else:
        # Provide a synthetic dataset
        from icsi.synthetic.generator import TrajectorySimulator, SyntheticEntity
        from icsi.synthetic.export import export_to_scene_frames
        sim = TrajectorySimulator(fps=10.0)
        sim.add_entity(SyntheticEntity("W1", "worker", start_pos=(0, 0), velocity=(1.0, 1.0), bbox_size=(0.5, 0.5)))
        sim.add_entity(SyntheticEntity("M1", "machinery", start_pos=(10, 10), velocity=(-1.0, -1.0), bbox_size=(2.0, 2.0)))
        frames = sim.simulate_frames(100)
        scene_frames = export_to_scene_frames(frames, "vid_synth")
        res = backtester.backtest_synthetic(rule, scene_frames)
        
    if "error" in res:
        raise HTTPException(status_code=400, detail=res["error"])
        
    return {"status": "SUCCESS", "stats": res}

@rules_router.post("/rules/activate", dependencies=[Depends(require_admin)])
def activate_rule(
    rule_json: Dict[str, Any] = Body(...), 
    force: bool = False, 
    override_reason: str = None
):
    try:
        rule = Rule(**rule_json)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid rule JSON: {str(e)}")
        
    if force:
        if not override_reason:
            raise HTTPException(status_code=400, detail="force=True requires an override_reason")
    else:
        # Must run backtest
        res = backtester.backtest_real(rule)
        if "error" in res:
            raise HTTPException(status_code=400, detail=f"Backtest failed: {res['error']}")
            
        precision = res.get("precision", 0)
        tp = res.get("true_positives", 0)
        if precision < 0.8 or tp < 1:
            raise HTTPException(
                status_code=400, 
                detail=f"Rule failed activation gate. Precision {precision} < 0.8 or TP {tp} < 1. Provide force=True and override_reason to bypass."
            )
            
    ACTIVE_RULES.append(rule)
    return {"status": "SUCCESS", "message": "Rule activated"}

@rules_router.get("/rules")
def list_rules():
    return {"active_rules": [json.loads(r.model_dump_json()) for r in ACTIVE_RULES]}
