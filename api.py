
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="RAG AI Chatbot API",
    description="API created for Software Quality Engineering Assignment 3",
    version="1.0.0"
)


class QuestionRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Question to validate"
    )


@app.get("/")
def home():
    return {
        "status": "success",
        "message": "RAG AI Chatbot API is running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "RAG AI Chatbot API"
    }


@app.post("/ask")
def ask_question(request: QuestionRequest):
    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    return {
        "status": "success",
        "question": question,
        "message": "Question received successfully",
        "answer": "This is an API validation response. It is not a real Gemini-generated answer."
    }
