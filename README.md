# AICTE-Internship — AI-Powered Resume Screening & Ranking System

A pair of Streamlit NLP web applications built for an **AICTE Internship** project to automatically parse candidate PDF resumes and rank applicants against a job description using **TF-IDF** and **FastText** cosine similarity.

---

## Intent

Created as an applied NLP internship deliverable to compare classical sparse bag-of-words representations (**TF-IDF**) against subword dense embeddings (**Gensim FastText**) for automated resume-to-job-description relevance scoring.

---

## Architecture & Workflow

```mermaid
flowchart LR
    JD[Job Description Text] --> V[Vectorizer / Embedding Model]
    PDFs[Uploaded PDF Resumes] --> EX[PyPDF2 Text Extraction]
    EX --> V
    V --> SIM[Cosine Similarity Scoring]
    SIM --> DF[Sorted Pandas DataFrame Results]
```

### Implementations

| File | Vectorization Approach | Key Details |
|---|---|---|
| `AI powered Resume Screening and Ranking System [TF-IDF].py` | `sklearn.feature_extraction.text.TfidfVectorizer` | Fits TF-IDF over `[job_description] + resumes` and ranks by cosine similarity (`0.0–1.0`). |
| `AI powered Resume Screening and Ranking System [FastText].py` | `gensim.models.FastText` (`vector_size=100, window=5, min_count=1, epochs=10`) | Tokenizes text, trains FastText embeddings over the input corpus, averages token vectors per resume, and ranks by cosine similarity. |

---

## Requirements & Versions

- **Language:** Python 3.9–3.11 recommended
- **Packages required:**
  - `streamlit`
  - `PyPDF2`
  - `pandas`
  - `scikit-learn`
  - `numpy` *(FastText script)*
  - `gensim` *(FastText script)*

---

## How to Clone & Run

1. **Clone the repository**
   ```bash
   git clone https://github.com/KarthikeyaSuppa/AICTE-Internship.git
   cd AICTE-Internship
   ```

2. **Install dependencies**
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # macOS/Linux: source .venv/bin/activate
   pip install streamlit PyPDF2 pandas scikit-learn numpy gensim
   ```

3. **Run either variant** *(quotes are required because filenames contain spaces and brackets)*:
   ```bash
   streamlit run "AI powered Resume Screening and Ranking System [TF-IDF].py"
   ```
   or:
   ```bash
   streamlit run "AI powered Resume Screening and Ranking System [FastText].py"
   ```

4. Paste a job description, upload one or more text-based `.pdf` resumes, and inspect the ranked similarity scores table.

---

## Version Changes & Evolution

- **March 23, 2025:** Initial release uploading both standalone TF-IDF and FastText Streamlit scripts.

---

## License

Distributed under the [MIT License](LICENSE).
