import math
from typing import Dict, List, Tuple, Any, Optional
import networkx as nx

class SceneGraphBuilder:
    """
    Builds a semantic and spatial Scene Graph from object detection bounding boxes
    and machine telemetry data.
    """
    def __init__(self, proximity_threshold_px: float = 150.0):
        self.proximity_threshold_px = proximity_threshold_px

    @staticmethod
    def get_centroid(bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
        """
        Calculates centroid of a bounding box (xmin, ymin, xmax, ymax).
        """
        xmin, ymin, xmax, ymax = bbox
        return (xmin + xmax) / 2.0, (ymin + ymax) / 2.0

    @staticmethod
    def compute_distance(pt1: Tuple[float, float], pt2: Tuple[float, float]) -> float:
        """
        Computes Euclidean distance between two 2D points.
        """
        return math.sqrt((pt1[0] - pt2[0])**2 + (pt1[1] - pt2[1])**2)

    @staticmethod
    def calculate_iou(boxA: Tuple[float, float, float, float], boxB: Tuple[float, float, float, float]) -> float:
        """
        Computes Intersection over Union (IoU) of two bounding boxes.
        """
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interArea = max(0.0, xB - xA) * max(0.0, yB - yA)
        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

        unionArea = boxAArea + boxBArea - interArea
        if unionArea <= 0:
            return 0.0
        return interArea / unionArea

    def build(self, detections: List[Dict[str, Any]], machinery_status: Dict[str, str]) -> nx.DiGraph:
        """
        Builds a NetworkX DiGraph representing entities and their spatial/semantic relationships.

        detections: List of dicts, each representing a detected object:
            {
                "id": str,
                "label": "worker" | "machinery" | "hard_hat" | "safety_vest" | "safety_glasses",
                "bbox": (xmin, ymin, xmax, ymax),
                "velocity": (vx, vy)
            }
        machinery_status: Dict mapping machine id to operational state (e.g. {"m1": "RUNNING"})
        """
        graph = nx.DiGraph()

        # 1. Add all detected entities as nodes
        for det in detections:
            entity_id = det["id"]
            label = det["label"]
            bbox = det["bbox"]
            velocity = det.get("velocity", (0.0, 0.0))
            
            # Enrich machine telemetry if applicable
            status = "N/A"
            if label == "machinery":
                status = machinery_status.get(entity_id, "IDLE")

            graph.add_node(
                entity_id,
                label=label,
                bbox=bbox,
                centroid=self.get_centroid(bbox),
                velocity=velocity,
                status=status
            )

        # 2. Extract relationships and construct edges
        nodes = list(graph.nodes(data=True))
        for i, (id_a, attr_a) in enumerate(nodes):
            for j, (id_b, attr_b) in enumerate(nodes):
                if id_a == id_b:
                    continue

                label_a = attr_a["label"]
                label_b = attr_b["label"]

                # Spatial relationship check: Worker and Machinery Proximity
                if label_a == "worker" and label_b == "machinery":
                    dist = self.compute_distance(attr_a["centroid"], attr_b["centroid"])
                    if dist <= self.proximity_threshold_px:
                        graph.add_edge(id_a, id_b, relation="close_to", distance=dist)
                        graph.add_edge(id_b, id_a, relation="close_to", distance=dist)

                # Semantic wear/containment relationship check: Worker and PPE
                # We assume a worker is "wearing" a piece of PPE if they overlap significantly or have high IoU.
                if label_a == "worker" and label_b in ["hard_hat", "safety_vest", "safety_glasses"]:
                    box_w = attr_a["bbox"]
                    box_p = attr_b["bbox"]
                    
                    # Compute spatial containment: is PPE bbox mostly inside the worker bbox?
                    # xmin, ymin, xmax, ymax
                    is_contained = (
                        box_p[0] >= box_w[0] - 20 and
                        box_p[1] >= box_w[1] - 20 and
                        box_p[2] <= box_w[2] + 20 and
                        box_p[3] <= box_w[3] + 20
                    )
                    
                    iou = self.calculate_iou(box_w, box_p)
                    
                    if is_contained or iou > 0.05:
                        graph.add_edge(id_a, id_b, relation="wearing")

        return graph

    def serialize_graph(self, graph: nx.DiGraph) -> Dict[str, Any]:
        """
        Serializes NetworkX graph to a dictionary format for API endpoints.
        """
        nodes = []
        for node_id, attrs in graph.nodes(data=True):
            node_data = {"id": node_id}
            node_data.update(attrs)
            nodes.append(node_data)

        edges = []
        for u, v, attrs in graph.edges(data=True):
            edge_data = {"source": u, "target": v}
            edge_data.update(attrs)
            edges.append(edge_data)

        return {"nodes": nodes, "edges": edges}
