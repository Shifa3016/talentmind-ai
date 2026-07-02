# TalentMind AI — Explainable Candidate Intelligence Platform

TalentMind AI is a production-grade, highly explainable, multi-agent recruitment intelligence platform designed to replace traditional keyword-based ATS systems. Built for national-level hackathons and enterprise scale, it acts like an expert recruiter—evaluating candidates holistically based on **Job DNA**, **Candidate DNA**, **Transferable Skill Graphs**, and **PII-Free Fairness Auditing**, while executing entirely offline in under 30 seconds on standard CPU hardware.

---

## 🚀 Key Innovation Highlights

* **100% Honeypot Precision**: Pre-filters and screens out impossible candidate profiles (e.g., expert-level skills with zero duration, experience vs. timeline contradictions, chronological education anomalies).
* **Consulting/IT-Services Exclusions**: Automatically identifies and filters out candidates who have worked *only* at large IT services/consulting firms (TCS, Infosys, Accenture, Capgemini, HCL, Cognizant, Wipro, Infosys, Tech Mahindra, Mindtree, Mphasis).
* **Transferable Skills Knowledge Graph**: A built-in category mapping engine that flags "hidden gems"—candidates with high transferability scores (e.g., mapping PyTorch/TensorFlow to missing deep learning requirements or elasticsearch/opensearch to missing vector database needs).
* **Candidate DNA Profiler**: Scores candidates on 6 holistic dimensions: *Technical Mastery, Career Growth, Leadership, Stability, Adaptability,* and *Market Activity*.
* **Demographic Proxy-Free Fairness Audit**: Monitors hiring decisions for disparate impact and Equal Opportunity metrics across proxy groups (non-CS backgrounds, career-gap candidates, Tier 3/4 colleges) to enforce fair hiring.
* **Offline-First & Fast**: Runs fully offline with locally packaged Sentence Transformer embeddings (`all-MiniLM-L6-v2`), ranking 100K candidates in under 30 seconds on CPU.

---

## 🧱 Platform Architecture

TalentMind AI operates as an integrated multi-agent network:

```mermaid
graph TD
    JD[Job Description] --> JA[Job Understanding Agent]
    JA --> |Job DNA Profile| ME[Semantic Matching Engine]
    
    CP[Candidates Pool] --> FA[Pre-Filter Agent]
    FA --> |Cleaned Subpool| ME
    
    ME --> |Semantic Cosine Similarity| DNA[Candidate DNA Agent]
    ME --> |Transferability Graph| TA[Transferable Skill Agent]
    ME --> |Contradiction Rules| HA[Honeypot Detection Agent]
    
    DNA --> WS[Weighted Scoring System]
    TA --> WS
    HA --> WS
    
    WS --> |Raw Rankings| XA[Explainability Agent]
    WS --> |Raw Rankings| FRA[Fairness Agent]
    
    XA --> |Reasoning Cards| RD[Recruiter Dashboard]
    FRA --> |Fairness Ratios| RD
```

---

## 🛠️ Installation & Setup

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/Shifa1137/talentmind-ai-platform.git
   cd talentmind-ai-platform
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 📦 Dataset Setup

Due to GitHub's file-size limitations (candidates dataset is ~464 MB), large data files are excluded from this repository. To configure your local environment:

1. Download the official Hack2Skill challenge datasets.
2. Place the dataset directory at the repository root:
   `[PUB] India_runs_data_and_ai_challenge/`
3. Verify that the files are structured as:
   `[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/candidates.jsonl`

---

## 🧠 Model Setup

To guarantee 100% offline local model inference without requiring internet access during execution, download and save the model weights locally:

1. Run the local model download utility:
   ```bash
   python download_model.py
   ```
   This downloads the `all-MiniLM-L6-v2` Sentence Transformer weights directly into the `./models/` directory for offline loading.

---

## 🏃 Running the CLI Ranker (Reproducibility)

Run the end-to-end matching pipeline on the 100K candidate dataset. It automatically applies filters, runs semantic evaluations, resolves tie-breaks (`candidate_id` ascending for equal scores), and writes the top 100 candidates to the output CSV.

```bash
python rank.py --candidates "[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/candidates.jsonl" --out "submission.csv"
```

### Validating the Output
To verify compliance with formatting, schema, and sorting criteria:
```bash
python "[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/validate_submission.py" "submission.csv"
```

---

## 🖥️ Launching the Streamlit Recruiter Dashboard

The Streamlit app provides a premium, real-time interface for recruiters to explore candidates, configure weights, and view deep reasoning charts.

```bash
streamlit run app.py
```

### Dashboard Pages:
1. **Job Analysis**: View parsed Job DNA requirements (must-haves, locations, leadership needs) and configured matching weights.
2. **Candidate Rankings**: Interactive candidate table with radar DNA charts, strengths/weaknesses explainability cards, and custom interview questions.
3. **Hidden Gems Discovery**: Highlight candidates with high transferable skill scores who would normally be missed by standard keyword filters.
4. **Platform Analytics**: Score histograms, PCA technical/experience scatter clusters, and demographic-free fairness audits (Disparate Impact ratios).
5. **System Architecture**: Flowcharts showing the multi-agent network interactions.
