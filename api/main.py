"""
FLARE API - FastAPI application for spam detection.
"""

import time
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    EmailInput,
    EmailBatchInput,
    PredictionOutput,
    BatchPredictionOutput,
    HealthResponse,
    ErrorResponse
)
from api.inference import get_pipeline, SpamInferencePipeline


# Lifespan context manager for startup/shutdown
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize pipeline on startup."""
    print("Starting FLARE API...")
    try:
        # Pre-load the pipeline
        get_pipeline()
        print("Pipeline loaded successfully!")
    except Exception as e:
        print(f"Warning: Could not pre-load pipeline: {e}")
        print("Pipeline will be loaded on first request.")
    
    yield
    
    print("Shutting down FLARE API...")


# Create FastAPI app
app = FastAPI(
    title="FLARE API",
    description="Fast Light ensemble Against Rogue Emails - Spam Detection API",
    version="1.0.0",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "name": "FLARE API",
        "description": "Fast Light ensemble Against Rogue Emails",
        "version": "1.0.0",
        "docs_url": "/docs",
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check API health status."""
    try:
        pipeline = get_pipeline()
        model_loaded = pipeline.classifier.model is not None
    except Exception:
        model_loaded = False
    
    return HealthResponse(
        status="healthy" if model_loaded else "degraded",
        model_loaded=model_loaded,
        version="1.0.0"
    )


@app.post(
    "/predict",
    response_model=PredictionOutput,
    responses={500: {"model": ErrorResponse}},
    tags=["Prediction"]
)
async def predict_spam(email: EmailInput):
    """
    Classify a single email as spam or ham.
    
    - **subject**: Email subject line
    - **body**: Email body content
    
    Returns classification result with confidence score.
    """
    start_time = time.perf_counter()
    
    try:
        pipeline = get_pipeline()
        
        prediction, confidence, spam_proba = pipeline.predict(
            email.subject,
            email.body
        )
        
        processing_time = (time.perf_counter() - start_time) * 1000
        
        return PredictionOutput(
            prediction=prediction,
            confidence=confidence,
            spam_probability=spam_proba,
            processing_time_ms=round(processing_time, 2)
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post(
    "/predict/batch",
    response_model=BatchPredictionOutput,
    responses={500: {"model": ErrorResponse}},
    tags=["Prediction"]
)
async def predict_batch(batch: EmailBatchInput):
    """
    Classify multiple emails in a single request.
    
    More efficient than calling /predict multiple times due to
    batched BERT inference.
    
    Maximum recommended batch size: 32 emails.
    """
    start_time = time.perf_counter()
    
    if len(batch.emails) > 100:
        raise HTTPException(
            status_code=400,
            detail="Batch size exceeds maximum of 100 emails"
        )
    
    try:
        pipeline = get_pipeline()
        
        # Prepare emails
        emails = [(e.subject, e.body) for e in batch.emails]
        
        # Batch predict
        results = pipeline.predict_batch(emails)
        
        total_time = (time.perf_counter() - start_time) * 1000
        time_per_email = total_time / len(emails) if emails else 0
        
        predictions = [
            PredictionOutput(
                prediction=pred,
                confidence=conf,
                spam_probability=proba,
                processing_time_ms=round(time_per_email, 2)
            )
            for pred, conf, proba in results
        ]
        
        return BatchPredictionOutput(
            predictions=predictions,
            total_processing_time_ms=round(total_time, 2)
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Batch prediction failed: {str(e)}"
        )


# Run with: uvicorn api.main:app --reload
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
