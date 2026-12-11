from fastapi import FastAPI

app = FastAPI(title="MIKAV Backend")


@app.get("/")
def home():
    return {"message": "Welcome to MIKAV Backend"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}

from pydantic import BaseModel

class User(BaseModel):
    name: str
    email: str

@app.post("/users")
def create_user(user: User):
    return {
        "message": "User received successfully",
        "user": user
    }

@app.get("/api")
def api_info():
    return {"project": "MIKAV", "version": "1.0"}