import streamlit as st
from PyPDF2 import PdfReader
import pandas as pd
import numpy as np
from gensim.models import FastText
from sklearn.metrics.pairwise import cosine_similarity

# Function to extract text from PDF
def extract_text_from_pdf(file):
    pdf = PdfReader(file)
    text = ""
    for page in pdf.pages:
        text += page.extract_text() or ""  # Handle NoneType cases
    return text

# Train FastText model
def train_fasttext(resumes):
    sentences = [text.split() for text in resumes]
    model = FastText(sentences, vector_size=100, window=5, min_count=1, workers=4, epochs=10)
    return model

# Function to compute similarity scores
def rank_resumes(job_description, resumes):
    model = train_fasttext([job_description] + resumes)

    def get_vector(text):
        words = text.split()
        vectors = [model.wv[word] for word in words if word in model.wv]
        return np.mean(vectors, axis=0) if vectors else np.zeros(100)  # Handle empty cases

    job_vector = get_vector(job_description)
    resume_vectors = [get_vector(resume) for resume in resumes]

    return cosine_similarity([job_vector], resume_vectors).flatten()

# Streamlit UI
st.title("AI Resume Screening & Candidate Ranking System    Using FastText")

# Job description input
st.header("Job Description")
job_description = st.text_area("Enter the job description")

# File uploader
st.header("Upload Resumes")
uploaded_files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)

if uploaded_files and job_description:
    st.header("Ranking Resumes")
    resumes = [extract_text_from_pdf(file) for file in uploaded_files]

    # Rank resumes
    scores = rank_resumes(job_description, resumes)

    # Display results
    results = pd.DataFrame({"Resume": [file.name for file in uploaded_files], "Score": scores})
    results = results.sort_values(by="Score", ascending=False)

    st.write(results)
