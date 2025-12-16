"""
Pydantic schemas for FLARE API.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


class EmailInput(BaseModel):
    """Input schema for single email classification."""
    
    subject: str = Field(
        default="",
        description="Email subject line"
    )
    body: str = Field(
        default="",
        description="Email body content"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "subject": "Congratulations! You've won!",
                "body": "Click here to claim your $1,000,000 prize."
            }
        }


class EmailBatchInput(BaseModel):
    """Input schema for batch email classification."""
    
    emails: List[EmailInput] = Field(
        description="List of emails to classify"
    )


class PredictionOutput(BaseModel):
    """Output schema for classification result."""
    
    prediction: str = Field(
        description="Classification result: 'spam' or 'ham'"
    )
    confidence: float = Field(
        description="Confidence score (0-1)",
        ge=0.0,
        le=1.0
    )
    spam_probability: float = Field(
        description="Probability that the email is spam",
        ge=0.0,
        le=1.0
    )
    processing_time_ms: float = Field(
        description="Time taken to process the request in milliseconds"
    )


class BatchPredictionOutput(BaseModel):
    """Output schema for batch classification."""
    
    predictions: List[PredictionOutput]
    total_processing_time_ms: float


class HealthResponse(BaseModel):
    """Health check response."""
    
    status: str = "healthy"
    model_loaded: bool = True
    version: str = "1.0.0"


class ErrorResponse(BaseModel):
    """Error response schema."""
    
    error: str
    detail: Optional[str] = None
