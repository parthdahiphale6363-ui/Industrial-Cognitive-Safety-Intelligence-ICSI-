import numpy as np
from typing import Dict, Any, List

def compute_ttc(pos1: np.ndarray, vel1: np.ndarray, radius1: float, pos2: np.ndarray, vel2: np.ndarray, radius2: float) -> float:
    """
    Computes Time-To-Collision (TTC) between two bounding spheres (circles in 2D).
    Returns TTC in seconds, or float('inf') if they will never collide.
    """
    dp = pos1 - pos2
    dv = vel1 - vel2
    
    a = np.dot(dv, dv)
    b = 2 * np.dot(dp, dv)
    c = np.dot(dp, dp) - (radius1 + radius2)**2
    
    # If they are already colliding
    if c <= 0:
        return 0.0
        
    # If they are moving apart
    if b >= 0:
        return float('inf')
        
    # Solve quadratic eq: a*t^2 + b*t + c = 0
    if a == 0:
        return float('inf')
        
    disc = b**2 - 4*a*c
    if disc < 0:
        return float('inf')
        
    t1 = (-b - np.sqrt(disc)) / (2*a)
    return float(t1) if t1 >= 0 else float('inf')

def label_scenario(frames: List[Dict[str, Any]], ttc_threshold: float = 2.0) -> str:
    """
    Analyzes a sequence of frames and returns a risk label:
    COLLISION: If TTC reaches 0.0
    NEAR_MISS: If min TTC > 0 but < ttc_threshold
    SAFE: If min TTC >= ttc_threshold
    """
    min_ttc = float('inf')
    
    for frame in frames:
        entities = frame["entities"]
        
        # Check pairwise TTC
        for i in range(len(entities)):
            for j in range(i + 1, len(entities)):
                e1 = entities[i]
                e2 = entities[j]
                
                pos1 = np.array(e1["position_m"])
                vel1 = np.array(e1["velocity_mps"])
                rad1 = max(e1["bbox"][2] - e1["bbox"][0], e1["bbox"][3] - e1["bbox"][1]) / 2.0
                
                pos2 = np.array(e2["position_m"])
                vel2 = np.array(e2["velocity_mps"])
                rad2 = max(e2["bbox"][2] - e2["bbox"][0], e2["bbox"][3] - e2["bbox"][1]) / 2.0
                
                ttc = compute_ttc(pos1, vel1, rad1, pos2, vel2, rad2)
                if ttc < min_ttc:
                    min_ttc = ttc
                    
    if min_ttc <= 0.0:
        return "COLLISION"
    elif min_ttc <= ttc_threshold:
        return "NEAR_MISS"
    else:
        return "SAFE"
