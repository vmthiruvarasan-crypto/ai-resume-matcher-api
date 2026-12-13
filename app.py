from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from analyzer import ResumeAnalyzer

app = FastAPI(
    title="AI Resume & JD Matcher API",
    description="Evaluates resume-to-job-description alignment using TF-IDF and Cosine Similarity.",
    version="1.0.0"
)

analyzer = ResumeAnalyzer()

class MatchRequest(BaseModel):
    resume_text: str = Field(..., min_length=20, description="Candidate resume text")
    job_description: str = Field(..., min_length=20, description="Target job description")

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/analyze")
def analyze_resume(payload: MatchRequest):
    try:
        return analyzer.match(payload.resume_text, payload.job_description)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
