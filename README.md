# AI Resume & Job Description Matcher API

A Python REST API built with **FastAPI** and **Scikit-Learn** that scores how well a resume matches a job description using TF-IDF vectorization, cosine similarity, and automated skill-gap detection.

## Features
- **Semantic Similarity Scoring:** Computes TF-IDF n-gram vectors and cosine similarity.
- **Skill-Gap Analysis:** Identifies matched and missing technical skills.
- **Production-Ready API:** Input validation via Pydantic and auto-generated Swagger docs (`/docs`).

## Run Locally
```bash
pip install -r requirements.txt
uvicorn app:app --reload
