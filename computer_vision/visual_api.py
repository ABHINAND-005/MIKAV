"""FastAPI router exposing MIKAV's Computer Vision & visual analysis endpoints."""

from uuid import UUID

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from computer_vision.session_tracker import VisualAnalysisEngine

router = APIRouter(prefix="/visual", tags=["Visual Analysis"])
visual_engine = VisualAnalysisEngine()


class VisualSessionStartRequest(BaseModel):
    """Request payload to initialize visual tracking for an interview session."""

    session_id: UUID


@router.post("/start", status_code=201)
def start_visual_session(payload: VisualSessionStartRequest):
    """Initialize visual analysis tracking for a given interview session_id."""
    return visual_engine.start_session(payload.session_id)


@router.post("/frame")
async def analyze_visual_frame(
    session_id: UUID = Form(...),
    file: UploadFile = File(...),
    timestamp_s: float | None = Form(None),
):
    """Process a single webcam frame (JPEG/PNG) for an active visual session."""
    image_bytes = await file.read()
    try:
        return visual_engine.process_image_bytes(
            session_id,
            image_bytes,
            timestamp_s=timestamp_s,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Visual session not found") from exc


@router.get("/status/{session_id}")
def get_visual_status(session_id: UUID):
    """Retrieve current aggregated visual metrics for a session."""
    try:
        return visual_engine.get_status(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Visual session not found") from exc


@router.post("/end/{session_id}")
def end_visual_session(session_id: UUID):
    """Finalize visual tracking and return the session summary report."""
    try:
        return visual_engine.end_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Visual session not found") from exc
