import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

COMMON_SKILLS = {
    "python", "sql", "aws", "docker", "kubernetes", "fastapi", "flask",
    "django", "react", "rag", "langchain", "nlp", "machine learning",
    "pandas", "numpy", "scikit-learn", "git", "linux", "rest api", "ci/cd"
}

class ResumeAnalyzer:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))

    def clean_text(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s\+\#\/\-]", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def extract_skills(self, text: str) -> set[str]:
        cleaned = self.clean_text(text)
        return {skill for skill in COMMON_SKILLS if re.search(rf"\b{re.escape(skill)}\b", cleaned)}

    def match(self, resume_text: str, job_description: str) -> dict:
        clean_resume = self.clean_text(resume_text)
        clean_jd = self.clean_text(job_description)

        tfidf_matrix = self.vectorizer.fit_transform([clean_resume, clean_jd])
        score = float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0])

        resume_skills = self.extract_skills(resume_text)
        jd_skills = self.extract_skills(job_description)

        matched = sorted(resume_skills & jd_skills)
        missing = sorted(jd_skills - resume_skills)

        return {
            "match_percentage": round(score * 100, 2),
            "matched_skills": matched,
            "missing_skills": missing,
            "recommendation": (
                "Strong fit" if score >= 0.65 else
                "Moderate fit — add missing keywords" if score >= 0.40 else
                "Low fit — tailor resume to role"
            )
        }
