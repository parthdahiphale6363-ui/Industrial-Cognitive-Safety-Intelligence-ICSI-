import numpy as np
from typing import Dict, List, Tuple

class SyntheticEntity:
    def __init__(self, id: str, class_name: str, start_pos: Tuple[float, float], velocity: Tuple[float, float], bbox_size: Tuple[float, float]):
        self.id = id
        self.class_name = class_name
        self.pos = np.array(start_pos, dtype=float)
        self.velocity = np.array(velocity, dtype=float)
        self.bbox_width = bbox_size[0]
        self.bbox_height = bbox_size[1]
        
    def step(self, dt: float):
        self.pos += self.velocity * dt

    def get_bbox(self) -> List[float]:
        # returns [x1, y1, x2, y2]
        x_center, y_center = self.pos
        x1 = x_center - self.bbox_width / 2
        y1 = y_center - self.bbox_height / 2
        x2 = x_center + self.bbox_width / 2
        y2 = y_center + self.bbox_height / 2
        return [float(x1), float(y1), float(x2), float(y2)]

class TrajectorySimulator:
    def __init__(self, fps: float = 25.0):
        self.fps = fps
        self.dt = 1.0 / fps
        self.entities: Dict[str, SyntheticEntity] = {}
        self.time_s = 0.0
        self.frames = []
        
    def add_entity(self, entity: SyntheticEntity):
        self.entities[entity.id] = entity
        
    def simulate_frames(self, num_frames: int):
        for _ in range(num_frames):
            frame_data = {
                "timestamp_s": self.time_s,
                "entities": []
            }
            
            for eid, ent in self.entities.items():
                ent.step(self.dt)
                
                frame_data["entities"].append({
                    "id": ent.id,
                    "class": ent.class_name,
                    "bbox": ent.get_bbox(),
                    "position_m": ent.pos.tolist(),
                    "velocity_mps": ent.velocity.tolist()
                })
                
            self.frames.append(frame_data)
            self.time_s += self.dt
            
        return self.frames
