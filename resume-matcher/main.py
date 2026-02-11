from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import pdfplumber
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

app = FastAPI()

# Enable CORS (allows frontend to talk to backend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load NLP model
nlp = spacy.load("en_core_web_sm")

def extract_text_from_pdf(file_path):
    with pdfplumber.open(file_path) as pdf:
        text = ""
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text

@app.post("/analyze")
async def analyze_resume(
    resume: UploadFile = File(...),
    job_description: str = Form(...)
):
    # 1. Read Resume
    resume_content = await resume.read()
    
    # Save temporarily to process with pdfplumber
    with open("temp_resume.pdf", "wb") as f:
        f.write(resume_content)
    
    resume_text = extract_text_from_pdf("temp_resume.pdf")
    cleaned_resume = clean_text(resume_text)
    cleaned_jd = clean_text(job_description)

    # 2. Match Score (TF-IDF + Cosine Similarity)
    # We combine both texts into a list to vectorize them together
    documents = [cleaned_resume, cleaned_jd]
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(documents)
    
    # Calculate similarity (0 to 1)
    match_percentage = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0] * 100

    # 3. Extract Skills & Missing Keywords
    # We process the Job Description to find "Entities" (Potential Skills)
    doc_jd = nlp(job_description)
    
    # Simple logic: If a token in JD is a noun/propn and not in Resume, mark as missing
    # (In a real production app, you'd use a predefined skills database)
    jd_tokens = set([token.text.lower() for token in doc_jd if token.pos_ in ["NOUN", "PROPN"] and not token.is_stop])
    resume_tokens = set(cleaned_resume.split())
    
    missing_keywords = list(jd_tokens - resume_tokens)

    return {
        "match_score": round(match_percentage, 2),
        "missing_keywords": missing_keywords[:10] # Top 10 missing
    }

# Mount static files to serve the HTML
app.mount("/", StaticFiles(directory="static", html=True), name="static")