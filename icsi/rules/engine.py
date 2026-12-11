import json
from typing import List, Dict, Any
from icsi.rules.dsl import Rule, LogicalOp, Condition
from icsi.scene_graph_builder import SceneGraphBuilder

class RuleEngine:
    def __init__(self):
        self.builder = SceneGraphBuilder()
        
    def evaluate_condition(self, condition: Condition, graph) -> bool:
        subject = condition.subject
        relation = condition.relation
        
        # Find all nodes matching the subject
        subject_nodes = [n for n, attrs in graph.nodes(data=True) if attrs.get("label") == subject]
        if not subject_nodes:
            return False
            
        for subj_node in subject_nodes:
            # Evaluate state
            if condition.state:
                attrs = graph.nodes[subj_node]
                # Fallback to checking label if we encode pose there, or we can check status
                if attrs.get("pose") == condition.state or attrs.get("status") == condition.state:
                    return True
                if condition.state == "missing_ppe" and attrs.get("missing_ppe"):
                    return True
                continue  # check the remaining subjects
                
            # Evaluate relation
            if relation and relation.type == "within_distance":
                target_label = relation.target
                max_dist = relation.value
                for target_node, target_attrs in graph.nodes(data=True):
                    if target_node != subj_node and target_attrs.get("label") == target_label:
                        # calculate distance in meters (mocked as px/100 for now if real distance missing)
                        dist = self.builder.compute_distance(graph.nodes[subj_node]["centroid"], target_attrs["centroid"])
                        # Synthetic frames provide explicit velocity/position in meters, let's assume dist is handled here
                        if dist <= max_dist:
                            return True
                            
        return False
        
    def evaluate_logic(self, logic: Any, graph) -> bool:
        if isinstance(logic, Condition):
            return self.evaluate_condition(logic, graph)
        elif isinstance(logic, LogicalOp):
            if logic.op == "AND":
                return all(self.evaluate_logic(cond, graph) for cond in logic.conditions)
            elif logic.op == "OR":
                return any(self.evaluate_logic(cond, graph) for cond in logic.conditions)
            elif logic.op == "NOT":
                return not self.evaluate_logic(logic.conditions[0], graph)
        return False

    def evaluate_timeline(self, rule: Rule, frames: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Evaluates a rule over a chronological list of scene frames.
        Returns a list of 'hits' (timestamps and evidence).
        """
        hits = []
        consecutive_start_time = None
        
        for frame in sorted(frames, key=lambda x: x.get("timestamp_s", 0)):
            ts = frame.get("timestamp_s", 0)
            
            entities = json.loads(frame.get("entities_json", "[]"))
            
            # Map for builder
            detections = []
            machinery_status = {}
            for e in entities:
                label = e.get("class", e.get("label", "unknown"))
                if label == "person": label = "worker"
                if label == "forklift": label = "machinery"
                
                det = {
                    "id": e.get("id"),
                    "label": label,
                    "bbox": e.get("bbox", [0,0,0,0]),
                    "velocity": e.get("velocity_mps", (0,0))
                }
                detections.append(det)
                if label == "machinery":
                    machinery_status[e.get("id")] = e.get("status", "IDLE")
            
            graph = self.builder.build(detections, machinery_status)
            
            # Inject per-entity state into the graph: "pose" (standing/fallen/slumped, from the
            # condition state machine), "state" (synthetic frames carry the pose there) and PPE.
            for e in entities:
                node_id = e.get("id")
                if node_id not in graph.nodes:
                    continue
                if e.get("pose"):
                    graph.nodes[node_id]["pose"] = e["pose"]
                if e.get("state"):
                    graph.nodes[node_id]["status"] = e["state"]
                if e.get("missing_ppe"):
                    graph.nodes[node_id]["missing_ppe"] = list(e["missing_ppe"])
                        
            is_true = self.evaluate_logic(rule.logic, graph)
            
            if is_true:
                if consecutive_start_time is None:
                    consecutive_start_time = ts
                
                duration = ts - consecutive_start_time
                if duration >= rule.min_seconds:
                    hits.append({
                        "timestamp_s": ts,
                        "message": rule.message,
                        "rule_name": rule.name
                    })
                    # Reset after a hit to avoid spamming every frame, or keep triggering
                    consecutive_start_time = None 
            else:
                consecutive_start_time = None
                
        return hits
