from enum import Enum
from uuid import uuid4

from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

app = FastAPI(title="MIKAV Backend")


@app.get("/")
def home():
    return {"message": "Welcome to MIKAV Backend"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}


class User(BaseModel):
    name: str
    email: str


class InterviewType(str, Enum):
    TECHNICAL = "technical"
    BEHAVIORAL = "behavioral"
    HR = "hr"


class SessionCreate(BaseModel):
    candidate_name: str = Field(..., min_length=1)
    interview_type: InterviewType

    @field_validator("candidate_name")
    @classmethod
    def candidate_name_must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("candidate_name must not be empty")
        return stripped


class SessionResponse(BaseModel):
    session_id: str
    candidate_name: str
    interview_type: InterviewType
    status: str = "created"


@app.post("/users")
def create_user(user: User):
    return {
        "message": "User received successfully",
        "user": user
    }


@app.get("/api")
def api_info():
    return {"project": "MIKAV", "version": "1.0"}


@app.post("/sessions", response_model=SessionResponse, status_code=201)
def create_session(session: SessionCreate):
    return SessionResponse(
        session_id=str(uuid4()),
        candidate_name=session.candidate_name,
        interview_type=session.interview_type,
        status="created",
    )