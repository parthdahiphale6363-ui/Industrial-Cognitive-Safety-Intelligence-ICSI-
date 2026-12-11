import math
from typing import Dict, Any, Tuple
import networkx as nx

class BaselineRiskEngine:
    """
    Computes a deterministic safety risk score using spatial distance,
    velocity vectors (TTC), machine telemetry, and worker PPE compliance.
    """
    def __init__(
        self,
        d_critical: float = 200.0,
        lambda_spatial: float = 2.0,
        lambda_temporal: float = 3.0,
        lambda_machine: float = 1.5,
        ppe_weights: Dict[str, float] = None
    ):
        self.d_critical = d_critical
        self.lambda_spatial = lambda_spatial
        self.lambda_temporal = lambda_temporal
        self.lambda_machine = lambda_machine
        
        # Default safety impact score reduction per PPE item worn
        self.ppe_weights = ppe_weights or {
            "hard_hat": 0.35,
            "safety_vest": 0.35,
            "safety_glasses": 0.20
        }

    @staticmethod
    def sigmoid(x: float) -> float:
        """
        Sigmoid activation function.
        """
        try:
            return 1.0 / (1.0 + math.exp(-x))
        except OverflowError:
            return 0.0 if x < 0 else 1.0

    def calculate_ttc(
        self,
        p_w: Tuple[float, float],
        v_w: Tuple[float, float],
        p_m: Tuple[float, float],
        v_m: Tuple[float, float]
    ) -> float:
        """
        Calculates Time-To-Collision (TTC) between worker (w) and machine (m).
        Returns infinity (or large number) if they are moving away or parallel.
        """
        # Relative position vector
        rx = p_m[0] - p_w[0]
        ry = p_m[1] - p_w[1]
        
        # Relative velocity vector
        vx = v_w[0] - v_m[0]
        vy = v_w[1] - v_m[1]
        
        # Dot product of relative position and velocity
        dot_rv = rx * vx + ry * vy
        
        if dot_rv <= 0:
            return float('inf')  # Moving away or stationary relative to each other
            
        v_rel_sq = vx**2 + vy**2
        if v_rel_sq == 0:
            return float('inf')
            
        # Projection of relative distance onto relative velocity vector
        ttc = dot_rv / v_rel_sq
        return max(0.0, ttc)

    def evaluate_risk(self, graph: nx.DiGraph) -> Dict[str, Any]:
        """
        Evaluates safety risk scores for all workers detected in the scene graph.
        Returns a dict mapping worker ID to risk details.
        """
        risk_results = {}
        
        # Extract workers and machinery
        workers = [n for n, attr in graph.nodes(data=True) if attr.get("label") == "worker"]
        machinery = [n for n, attr in graph.nodes(data=True) if attr.get("label") == "machinery"]

        for w_id in workers:
            w_attr = graph.nodes[w_id]
            w_centroid = w_attr["centroid"]
            w_velocity = w_attr["velocity"]
            
            # Find PPE worn by worker (edges pointing from worker to PPE with 'wearing' relation)
            worn_ppe = []
            for _, target, edge_attr in graph.out_edges(w_id, data=True):
                if edge_attr.get("relation") == "wearing":
                    target_label = graph.nodes[target].get("label")
                    worn_ppe.append(target_label)

            # Compute PPE reduction factor
            ppe_reduction = sum(self.ppe_weights.get(item, 0.0) for item in worn_ppe)

            highest_machine_risk = 0.0
            primary_hazard_source = "None"
            individual_risks = []

            for m_id in machinery:
                m_attr = graph.nodes[m_id]
                m_centroid = m_attr["centroid"]
                m_velocity = m_attr["velocity"]
                m_status = m_attr.get("status", "IDLE")

                # Spatial proximity component
                dist = math.sqrt((w_centroid[0] - m_centroid[0])**2 + (w_centroid[1] - m_centroid[1])**2)
                psi_spatial = max(0.0, 1.0 - (dist / self.d_critical))

                # Temporal trajectory component
                ttc = self.calculate_ttc(w_centroid, w_velocity, m_centroid, m_velocity)
                
                # Approach alignment: cosine between the worker->machine line of sight and the
                # relative velocity of the worker w.r.t. the machine. 1.0 = closing head-on,
                # 0.0 = moving tangentially or apart. Using relative motion (not the angle between
                # the two absolute velocities) correctly scores head-on approaches, which have
                # opposite absolute velocities, and single-mover approaches (one party stationary).
                rel_px = m_centroid[0] - w_centroid[0]
                rel_py = m_centroid[1] - w_centroid[1]
                rel_vx = w_velocity[0] - m_velocity[0]
                rel_vy = w_velocity[1] - m_velocity[1]
                rel_p_mag = math.hypot(rel_px, rel_py)
                rel_v_mag = math.hypot(rel_vx, rel_vy)
                if rel_p_mag > 0 and rel_v_mag > 0:
                    cos_theta = max(0.0, (rel_px * rel_vx + rel_py * rel_vy) / (rel_p_mag * rel_v_mag))
                else:
                    cos_theta = 0.0

                if ttc == float('inf'):
                    phi_temporal = 0.0
                else:
                    phi_temporal = cos_theta * math.exp(-ttc)

                # Machine state hazard weight
                omega_mach = 1.0 if m_status == "RUNNING" else (0.1 if m_status == "IDLE" else 0.5)

                # Aggregate pre-activated risk score
                raw_risk_score = (
                    self.lambda_spatial * psi_spatial +
                    self.lambda_temporal * phi_temporal +
                    self.lambda_machine * omega_mach -
                    ppe_reduction
                )

                risk_probability = self.sigmoid(raw_risk_score)
                
                individual_risks.append({
                    "machine_id": m_id,
                    "distance": dist,
                    "ttc": "inf" if ttc == float('inf') else round(ttc, 2),
                    "raw_risk": round(raw_risk_score, 3),
                    "probability": round(risk_probability, 3)
                })

                if risk_probability > highest_machine_risk:
                    highest_machine_risk = risk_probability
                    primary_hazard_source = m_id

            # Determine missing PPE items
            missing_ppe = [ppe for ppe in self.ppe_weights.keys() if ppe not in worn_ppe]

            # If no machinery exists, baseline risk depends on missing PPE and general parameters
            if not machinery:
                raw_risk_score = 0.5 - ppe_reduction
                highest_machine_risk = self.sigmoid(raw_risk_score)

            risk_results[w_id] = {
                "overall_risk_score": round(highest_machine_risk, 3),
                "primary_hazard_source": primary_hazard_source,
                "worn_ppe": worn_ppe,
                "missing_ppe": missing_ppe,
                "machinery_risk_breakdown": individual_risks,
                "status": "DANGER" if highest_machine_risk > 0.7 else ("WARNING" if highest_machine_risk > 0.4 else "SAFE")
            }

        return risk_results
