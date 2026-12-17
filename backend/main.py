from enum import Enum
from pathlib import Path
import sys
from typing import TypeVar
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from computer_vision.visual_api import router as visual_router

app = FastAPI(title="MIKAV Backend")
app.include_router(visual_router)
T = TypeVar("T")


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


class SessionStatus(str, Enum):
    CREATED = "created"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


ALLOWED_STATUS_TRANSITIONS: dict[SessionStatus, set[SessionStatus]] = {
    SessionStatus.CREATED: {SessionStatus.IN_PROGRESS, SessionStatus.CANCELLED},
    SessionStatus.IN_PROGRESS: {SessionStatus.COMPLETED, SessionStatus.CANCELLED},
    SessionStatus.COMPLETED: set(),
    SessionStatus.CANCELLED: set(),
}


class QuestionDifficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


def _validate_non_blank(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be empty")
    return stripped


class SessionCreate(BaseModel):
    candidate_name: str = Field(..., min_length=1)
    interview_type: InterviewType

    @field_validator("candidate_name")
    @classmethod
    def candidate_name_must_not_be_blank(cls, value: str) -> str:
        return _validate_non_blank(value, "candidate_name")


class SessionStatusUpdate(BaseModel):
    status: SessionStatus


class SessionResponse(BaseModel):
    session_id: str
    candidate_name: str
    interview_type: InterviewType
    status: SessionStatus = SessionStatus.CREATED


class QuestionCreate(BaseModel):
    question_text: str = Field(..., min_length=1)
    interview_type: InterviewType
    difficulty: QuestionDifficulty

    @field_validator("question_text")
    @classmethod
    def question_text_must_not_be_blank(cls, value: str) -> str:
        return _validate_non_blank(value, "question_text")


class Question(BaseModel):
    question_id: UUID
    question_text: str
    interview_type: InterviewType
    difficulty: QuestionDifficulty


@app.post("/users")
def create_user(user: User):
    return {
        "message": "User received successfully",
        "user": user
    }


@app.get("/api")
def api_info():
    return {"project": "MIKAV", "version": "1.0"}


sessions_store: dict[UUID, SessionResponse] = {}
questions_store: dict[UUID, Question] = {}


def _get_or_404(store: dict[UUID, T], item_id: UUID, detail: str) -> T:
    item = store.get(item_id)
    if item is None:
        raise HTTPException(status_code=404, detail=detail)
    return item


@app.post("/sessions", response_model=SessionResponse, status_code=201)
def create_session(session: SessionCreate):
    session_id = uuid4()
    created_session = SessionResponse(
        session_id=str(session_id),
        candidate_name=session.candidate_name,
        interview_type=session.interview_type,
        status=SessionStatus.CREATED,
    )
    sessions_store[session_id] = created_session
    return created_session


@app.get("/sessions/{session_id}", response_model=SessionResponse)
def get_session(session_id: UUID):
    return _get_or_404(sessions_store, session_id, "Session not found")


@app.patch("/sessions/{session_id}/status", response_model=SessionResponse)
def update_session_status(session_id: UUID, status_update: SessionStatusUpdate):
    stored_session = _get_or_404(sessions_store, session_id, "Session not found")
    allowed_next = ALLOWED_STATUS_TRANSITIONS[stored_session.status]
    if status_update.status not in allowed_next:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Cannot transition session status from "
                f"'{stored_session.status.value}' to '{status_update.status.value}'"
            ),
        )
    updated_session = stored_session.model_copy(update={"status": status_update.status})
    sessions_store[session_id] = updated_session
    return updated_session


@app.post("/questions", response_model=Question, status_code=201)
def create_question(question: QuestionCreate):
    question_id = uuid4()
    created_question = Question(
        question_id=question_id,
        question_text=question.question_text,
        interview_type=question.interview_type,
        difficulty=question.difficulty,
    )
    questions_store[question_id] = created_question
    return created_question


@app.get("/questions", response_model=list[Question])
def list_questions(
    interview_type: InterviewType | None = None,
    difficulty: QuestionDifficulty | None = None,
):
    results = list(questions_store.values())
    if interview_type is not None:
        results = [q for q in results if q.interview_type == interview_type]
    if difficulty is not None:
        results = [q for q in results if q.difficulty == difficulty]
    return results


@app.get("/questions/{question_id}", response_model=Question)
def get_question(question_id: UUID):
    return _get_or_404(questions_store, question_id, "Question not found")