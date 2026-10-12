from __future__ import annotations
from pydantic import BaseModel, Field
from typing import List, Optional, Literal, Union

class Relation(BaseModel):
    type: Literal["within_distance", "inside_zone", "above", "speed_above"]
    target: Optional[str] = Field(None, description="The target entity label or zone name, e.g., 'machinery', 'rest_zone'")
    value: Optional[float] = Field(None, description="Numeric value for distance (meters) or speed (m/s)")
    
    class Config:
        extra = "forbid"

class Condition(BaseModel):
    subject: str = Field(..., description="The main entity label to check, e.g., 'worker', 'machinery'")
    relation: Optional[Relation] = None
    state: Optional[Literal["standing", "fallen", "slumped", "missing_ppe"]] = Field(None, description="Optional expected state/pose of the subject")
    
    class Config:
        extra = "forbid"

class LogicalOp(BaseModel):
    op: Literal["AND", "OR", "NOT"]
    conditions: List[Union[LogicalOp, Condition]]
    
    class Config:
        extra = "forbid"

class Rule(BaseModel):
    name: str = Field(..., description="A short, unique name for the rule")
    description: str = Field(..., description="A human-readable description of what the rule checks")
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    message: str = Field(..., description="The alert message to display when the rule fires")
    min_seconds: float = Field(0.0, description="The minimum continuous duration in seconds the logic must be true before firing")
    logic: Union[LogicalOp, Condition]
    
    class Config:
        extra = "forbid"
