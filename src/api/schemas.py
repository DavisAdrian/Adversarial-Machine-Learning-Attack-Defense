"""Pydantic schemas for API requests/responses."""

from typing import List, Optional
from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    """Request schema for prediction endpoint."""
    image: str = Field(..., description="Base64 encoded image")


class PredictionResponse(BaseModel):
    """Response schema for prediction endpoint."""
    prediction: int = Field(..., description="Predicted class")
    confidence: float = Field(..., description="Prediction confidence")
    probabilities: List[float] = Field(..., description="Class probabilities")


class AttackRequest(BaseModel):
    """Request schema for attack endpoint."""
    image: str = Field(..., description="Base64 encoded image")
    true_label: int = Field(..., description="True label of the image")
    attack_type: str = Field(default="fgsm", description="Type of attack (fgsm, pgd, bim)")
    epsilon: float = Field(default=0.3, description="Perturbation magnitude")


class AttackResponse(BaseModel):
    """Response schema for attack endpoint."""
    adversarial_image: str = Field(..., description="Base64 encoded adversarial image")
    original_prediction: int = Field(..., description="Original prediction")
    adversarial_prediction: int = Field(..., description="Prediction on adversarial image")
    confidence: float = Field(..., description="Confidence on adversarial prediction")
    perturbation_magnitude: float = Field(..., description="L-inf perturbation magnitude")


class DefenseRequest(BaseModel):
    """Request schema for defense endpoint."""
    image: str = Field(..., description="Base64 encoded image")
    defense_types: List[str] = Field(
        default=["gaussian_blur"],
        description="List of defenses to apply"
    )


class DefenseResponse(BaseModel):
    """Response schema for defense endpoint."""
    defended_image: str = Field(..., description="Base64 encoded defended image")
    prediction: int = Field(..., description="Prediction on defended image")
    confidence: float = Field(..., description="Prediction confidence")
    defense_applied: List[str] = Field(..., description="Defenses that were applied")
