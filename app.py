import streamlit as st
import os
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
from src.matching.engine import SemanticMatchingEngine
from src.matching.fairness import FairnessAgent
from src.agents.job_agent import JobUnderstandingAgent

# Page configuration for premium styling
st.set_page_config(
    page_title="TalentMind AI — Explainable Candidate Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling (Glassmorphism & Dark Mode Aesthetic)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .main {
        background-color: #0E1117;
        color: #F0F2F6;
    }
    
    /* Card design */
    .premium-card, div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 20px;
        backdrop-filter: blur(10px);
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.2);
        transition: transform 0.2s ease, border 0.2s ease;
    }
    .premium-card:hover, div[data-testid="stVerticalBlockBorderWrapper"]:hover {
        transform: translateY(-2px);
        border-color: rgba(255, 255, 255, 0.15) !important;
    }
    
    /* Header styling */
    .premium-title {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #00C6FF, #0072FF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 8px;
    }
    .premium-subtitle {
        font-size: 1.1rem;
        color: #8C96A8;
        margin-bottom: 30px;
    }
    
    /* Recommendation badges */
    .badge {
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
    }
    .badge-strong {
        background-color: rgba(0, 200, 115, 0.15);
        color: #00FF90;
        border: 1px solid rgba(0, 200, 115, 0.3);
    }
    .badge-consider {
        background-color: rgba(255, 170, 0, 0.15);
        color: #FFAA00;
        border: 1px solid rgba(255, 170, 0, 0.3);
    }
    .badge-reject {
        background-color: rgba(255, 70, 70, 0.15);
        color: #FF4646;
        border: 1px solid rgba(255, 70, 70, 0.3);
    }
    
    /* Score display */
    .score-circle {
        font-size: 2rem;
        font-weight: 700;
        color: #00C6FF;
    }
</style>
""", unsafe_allow_html=True)

# Define paths
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
CANDIDATES_PATH = os.path.join(DATA_DIR, 'candidates.jsonl')
JD_PATH = os.path.join(DATA_DIR, 'job_description.docx')

# --- Caching Data Loading and Model initialization ---
@st.cache_data
def load_candidates_cached():
    candidates = []
    if not os.path.exists(CANDIDATES_PATH):
        # Fallback if path is in current folder
        path = 'candidates.jsonl'
        if not os.path.exists(path):
            return []
    else:
        path = CANDIDATES_PATH
        
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                candidates.append(json.loads(line))
    return candidates

@st.cache_resource
def get_engine():
    # Model path
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'all-MiniLM-L6-v2')
    return SemanticMatchingEngine(model_path=model_path)

@st.cache_resource
def get_fairness_agent():
    return FairnessAgent()

@st.cache_data
def load_jd_text():
    import zipfile
    import xml.etree.ElementTree as ET
    if not os.path.exists(JD_PATH):
        path = 'job_description.docx'
        if not os.path.exists(path):
            return "Senior AI/ML Research Engineer role details missing."
    else:
        path = JD_PATH
        
    try:
        with zipfile.ZipFile(path) as z:
            xml_content = z.read('word/document.xml')
        root = ET.fromstring(xml_content)
        texts = []
        for elem in root.iter():
            if elem.tag.endswith('t') and elem.text:
                texts.append(elem.text)
            elif elem.tag.endswith('p'):
                texts.append('\n')
        return "".join(texts)
    except:
        return "Senior AI/ML Research Engineer. Requires Sentence Transformers, Vector DBs, PyTorch, FAISS, evaluation."

# Sidebar JD source configuration
st.sidebar.markdown("### 📄 Job Description Source")
jd_source = st.sidebar.selectbox("Select target JD:", ["Default (Senior AI/ML Research Engineer)", "Custom / Input new JD"])

default_jd_text = load_jd_text()

if jd_source == "Default (Senior AI/ML Research Engineer)":
    jd_text = default_jd_text
else:
    jd_text = st.sidebar.text_area("Target Job Description text:", value=default_jd_text, height=350)

job_agent = JobUnderstandingAgent()
job_dna = job_agent.parse_job_description(jd_text)
fairness_agent = get_fairness_agent()

# Sidebar weight controls
st.sidebar.markdown("### 🧠 TalentMind AI Panel")
st.sidebar.markdown("Adjust matching parameters in real-time:")

w_tech = st.sidebar.slider("Technical Fit Weight", 0, 100, 40, 5) / 100.0
w_exp = st.sidebar.slider("Experience Fit Weight", 0, 100, 20, 5) / 100.0
w_growth = st.sidebar.slider("Career Growth Weight", 0, 100, 15, 5) / 100.0
w_behav = st.sidebar.slider("Behavioral Alignment Weight", 0, 100, 10, 5) / 100.0
w_trans = st.sidebar.slider("Transferable Skills Weight", 0, 100, 10, 5) / 100.0
w_cult = st.sidebar.slider("Cultural Alignment Weight", 0, 100, 5, 5) / 100.0

# Normalize weights if sum != 1.0
total_w = w_tech + w_exp + w_growth + w_behav + w_trans + w_cult
if abs(total_w - 1.0) > 0.001:
    st.sidebar.warning(f"Weights sum to {total_w:.2f}. Normalizing to 1.0.")
    w_tech /= total_w
    w_exp /= total_w
    w_growth /= total_w
    w_behav /= total_w
    w_trans /= total_w
    w_cult /= total_w

weights = {
    "tech_fit": w_tech,
    "exp_fit": w_exp,
    "growth_fit": w_growth,
    "behavioral_fit": w_behav,
    "transferable_fit": w_trans,
    "cultural_fit": w_cult
}

cache_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_cache", "evaluated_candidates.json")

# Helper to compute candidate embeddings only ONCE
@st.cache_resource
def get_candidate_embeddings(_engine, _candidates):
    # Try loading from npy cache first
    cache_dir = os.path.dirname(cache_path)
    npy_path = os.path.join(cache_dir, "candidate_embeddings.npy")
    if os.path.exists(npy_path):
        return np.load(npy_path)
        
    # Fallback to model encoding if npy file is missing
    cand_texts = []
    for c in _candidates:
        cand = c.get("candidate_data", c)
        profile = cand.get("profile", {})
        skills_str = ", ".join([s.get("name", "") for s in cand.get("skills", [])])
        career_desc = " ".join([job.get("description", "") for job in cand.get("career_history", [])])
        cand_text = f"Title: {profile.get('current_title', '')} | Summary: {profile.get('summary', '')} | Skills: {skills_str} | Career: {career_desc}"
        cand_texts.append(cand_text)
    return _engine.model.encode(cand_texts, convert_to_tensor=False)

# Helper to compute semantic similarities in numpy (instant!)
def compute_semantic_scores(jd_text, _evaluated_pool):
    engine = get_engine()
    cand_embs = get_candidate_embeddings(engine, _evaluated_pool)
    jd_emb = engine.model.encode(jd_text, convert_to_tensor=False)
    
    cand_norms = np.linalg.norm(cand_embs, axis=1)
    jd_norm = np.linalg.norm(jd_emb)
    
    if jd_norm > 0:
        cos_scores = np.dot(cand_embs, jd_emb) / (cand_norms * jd_norm)
    else:
        cos_scores = np.zeros(len(_evaluated_pool))
        
    return (cos_scores + 1.0) / 2.0 * 100.0

# Dynamic candidate rankings generator (takes ~20ms!)
@st.cache_data
def get_dynamic_candidate_rankings(jd_text, _evaluated_pool, _semantic_scores, weights):
    job_agent = JobUnderstandingAgent()
    job_dna = job_agent.parse_job_description(jd_text)
    job_must_skills = job_dna.get("must_have_skills", [])
    
    engine = get_engine()
    rankings = []
    
    for idx, item in enumerate(_evaluated_pool):
        cand = item["candidate_data"]
        cand_skills_list = [s.get("name", "") for s in cand.get("skills", [])]
        
        # A. Tech Fit Score
        semantic_score = _semantic_scores[idx]
        direct_overlap = 0
        if job_must_skills:
            direct_overlap = sum(1 for js in job_must_skills if js.lower() in [cs.lower() for cs in cand_skills_list])
            overlap_ratio = (direct_overlap / len(job_must_skills)) * 100.0
        else:
            overlap_ratio = 80.0
        tech_fit_score = semantic_score * 0.60 + overlap_ratio * 0.40
        
        # B. Experience Score
        exp = cand.get("profile", {}).get("years_of_experience", 0)
        target_min = job_dna.get("min_experience", 5.0)
        target_max = job_dna.get("max_experience", 9.0)
        if target_min <= exp <= target_max:
            exp_score = 100.0
        elif exp < target_min:
            exp_score = max(0.0, 100.0 - (target_min - exp) * 20.0)
        else:
            exp_score = max(0.0, 100.0 - (exp - target_max) * 8.0)
            
        # C. Growth and Behavioral (Pre-computed Stability / Platform Activity)
        growth_score = item["growth_fit"]
        behavior_score = item["behavioral_fit"]
        
        # D. Transferable Skills Score
        transfer_score, transfer_details = engine.calculate_transferability(cand_skills_list, job_must_skills)
        
        # E. Cultural Alignment Score
        cultural_score = 50.0
        loc_pref = [loc.lower() for loc in job_dna.get("locations", [])]
        cand_location = cand.get("profile", {}).get("location", "").lower()
        is_local = any(loc in cand_location for loc in loc_pref)
        signals = cand.get("redrob_signals", {})
        if is_local:
            cultural_score += 30.0
        elif signals.get("willing_to_relocate", False):
            cultural_score += 15.0
        notice = signals.get("notice_period_days", 90)
        if notice <= 30:
            cultural_score += 20.0
        elif notice <= 60:
            cultural_score += 10.0
        cultural_score = min(cultural_score, 100.0)
        
        # Composite Score
        composite_score = (
            tech_fit_score * weights["tech_fit"] +
            exp_score * weights["exp_fit"] +
            growth_score * weights["growth_fit"] +
            behavior_score * weights["behavioral_fit"] +
            transfer_score * weights["transferable_fit"] +
            cultural_score * weights["cultural_fit"]
        )
        
        # Hidden Gem check
        hidden_gem_confidence = 0.0
        is_hidden_gem = False
        if overlap_ratio < 40.0 and transfer_score >= 70.0:
            is_hidden_gem = True
            hidden_gem_confidence = (transfer_score * 0.60 + semantic_score * 0.40)
            
        # Strengths & Weaknesses
        strengths = []
        if tech_fit_score >= 80: strengths.append("Strong technical/skills matching")
        if exp_score >= 90: strengths.append("Ideal seniority & experience range")
        if growth_score >= 80: strengths.append("Strong career progression & product experience")
        if behavior_score >= 75: strengths.append("High platform activity & recruiter responsiveness")
        if notice <= 30: strengths.append("Short notice period (<30 days)")
        
        weaknesses = []
        if direct_overlap < len(job_must_skills) * 0.4:
            weaknesses.append("Missing multiple exact skill keywords")
        if exp < target_min:
            weaknesses.append("Lacks desired years of experience")
        elif exp > target_max:
            weaknesses.append("Overqualified/more senior than role targeted")
        
        # Check stability anomalies from pre-computed list
        if "Frequent job switching" in "".join(item.get("weaknesses", [])):
            weaknesses.append("Frequent job switching (average tenure < 18 mos)")
        if "no recent technical coding" in "".join(item.get("weaknesses", [])) or "no code" in "".join(item.get("weaknesses", [])) or "no-code" in "".join(item.get("weaknesses", [])):
            weaknesses.append("Architect with no recent technical coding responsibilities")
        if notice > 60:
            weaknesses.append(f"Long notice period ({notice} days)")
        if not is_local and not signals.get("willing_to_relocate", False):
            weaknesses.append("Located outside target office regions and unwilling to relocate")
            
        trans_highlights = []
        for missing_s, info in transfer_details.items():
            if info["score"] >= 80.0 and info["siblings"]:
                trans_highlights.append(f"Missing '{missing_s}' but has strong '{', '.join(info['siblings'])}'")
                
        interview_focus = []
        if transfer_details:
            sorted_trans = sorted(transfer_details.items(), key=lambda x: x[1]["score"], reverse=True)
            for missing_s, info in sorted_trans[:3]:
                if info["siblings"]:
                    interview_focus.append(f"ANN Search/Retrieval using {info['siblings'][0]}")
        if not interview_focus:
            interview_focus = ["Design of embedding pipelines", "Semantic retrieval scaling", "NDCG evaluation metrics"]
            
        recommendation = "REJECT"
        if composite_score >= 82.0:
            recommendation = "STRONG HIRE"
        elif composite_score >= 65.0:
            recommendation = "CONSIDER"
            
        reasoning_summary = f"{cand.get('profile', {}).get('current_title', 'Engineer')} with {exp:.1f} yrs exp. Tech Match: {tech_fit_score:.1f}%. Growth: {growth_score:.1f}%."
        if is_hidden_gem:
            reasoning_summary += f" [Hidden Gem: {hidden_gem_confidence:.1f}% Transferable Match]"
            
        rankings.append({
            "candidate_id": item["candidate_id"],
            "score": composite_score,
            "semantic_score": float(semantic_score),
            "tech_fit": float(tech_fit_score),
            "exp_fit": float(exp_score),
            "growth_fit": float(growth_score),
            "behavioral_fit": float(behavior_score),
            "transferable_fit": float(transfer_score),
            "cultural_fit": float(cultural_score),
            "is_hidden_gem": is_hidden_gem,
            "hidden_gem_score": float(hidden_gem_confidence),
            "recommendation": recommendation,
            "strengths": strengths,
            "weaknesses": weaknesses,
            "transfer_highlights": trans_highlights,
            "interview_focus": interview_focus,
            "reasoning_summary": reasoning_summary,
            "candidate_data": cand,
            "dna_profile": item["dna_profile"],
            "rank": 0
        })
        
    rankings.sort(key=lambda x: (-float(f"{x['score']/100.0:.4f}"), x["candidate_id"]))
    for idx, r in enumerate(rankings):
        r["rank"] = idx + 1
    return rankings

# Load base pool from cache
if os.path.exists(cache_path):
    with open(cache_path, "r", encoding="utf-8") as f:
        evaluated_candidates = json.load(f)
else:
    evaluated_candidates = []

is_default_jd = (jd_text.strip() == default_jd_text.strip())

if is_default_jd and len(evaluated_candidates) > 0:
    # ----------------------------------------------------
    # FAST PATH (Pre-computed default JD match)
    # ----------------------------------------------------
    @st.cache_data
    def get_rankings_default(weights):
        rankings = []
        for item in evaluated_candidates:
            raw_score = (
                item.get("tech_fit", 0.0) * weights["tech_fit"] +
                item.get("exp_fit", 0.0) * weights["exp_fit"] +
                item.get("growth_fit", 0.0) * weights["growth_fit"] +
                item.get("behavioral_fit", 0.0) * weights["behavioral_fit"] +
                item.get("transferable_fit", 0.0) * weights["transferable_fit"] +
                item.get("cultural_fit", 0.0) * weights["cultural_fit"]
            )
            new_item = item.copy()
            new_item["score"] = raw_score
            new_item["formatted_score_val"] = float(f"{raw_score/100.0:.4f}")
            rankings.append(new_item)
        rankings.sort(key=lambda x: (-x["formatted_score_val"], x["candidate_id"]))
        for idx, item in enumerate(rankings):
            item["rank"] = idx + 1
        return rankings
        
    rankings = get_rankings_default(weights)
    filtered_pool = evaluated_candidates
    candidates_pool_lazy = None
else:
    # ----------------------------------------------------
    # ULTRA-FAST DYNAMIC PATH (Custom JD in under 100ms)
    # ----------------------------------------------------
    if len(evaluated_candidates) == 0:
        # Fallback if no cache files are found at all (slow path)
        engine = get_engine()
        candidates_pool = load_candidates_cached()
        filtered_pool = engine.pre_filter_candidates(candidates_pool)
        rankings = engine.rank_candidates(filtered_pool, jd_text, weights=weights)
        for idx, item in enumerate(rankings):
            item["rank"] = idx + 1
        candidates_pool_lazy = candidates_pool
    else:
        # Use our ultra-fast numpy scoring engine!
        with st.spinner("Analyzing custom Job Description and re-indexing candidates..."):
            semantic_scores = compute_semantic_scores(jd_text, evaluated_candidates)
            rankings = get_dynamic_candidate_rankings(jd_text, evaluated_candidates, list(semantic_scores), weights)
        filtered_pool = evaluated_candidates
        candidates_pool_lazy = None

# Main Navigation Tabs
st.markdown("<div class='premium-title'>🧠 TalentMind AI</div>", unsafe_allow_html=True)
st.markdown("<div class='premium-subtitle'>Explainable Multi-Agent Candidate Intelligence Platform</div>", unsafe_allow_html=True)

menu = ["Job Analysis", "Candidate Rankings", "Hidden Gems Discovery", "Platform Analytics", "System Architecture"]
tab1, tab2, tab3, tab4, tab5 = st.tabs(menu)

# ==========================================
# TAB 1: JOB ANALYSIS
# ==========================================
with tab1:
    st.markdown("### 📋 Dynamic Role Parsing")
    st.markdown("Our **Job Understanding Agent** parsed the job description and generated this structured Job DNA:")
    
    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.markdown("#### 🎯 Role Requirements")
            st.write(f"**Target Seniority:** {job_dna['seniority']}")
            st.write(f"**Experience Range:** {job_dna['min_experience']:.1f} to {job_dna['max_experience']:.1f} Years")
            st.write(f"**Leadership Required:** {'Yes (High)' if job_dna['leadership_required'] else 'No'}")
            st.write(f"**Target Offices:** {', '.join(job_dna['locations'])}")
        
        with st.container(border=True):
            st.markdown("#### 🛠️ Skill Inventory")
            st.write("**Must-Have Core Skills:**")
            st.write(", ".join([f"`{s}`" for s in job_dna["must_have_skills"]]))
            st.write("**Preferred/Nice-To-Have Skills:**")
            if job_dna["nice_to_have_skills"]:
                st.write(", ".join([f"`{s}`" for s in job_dna["nice_to_have_skills"]]))
            else:
                st.write("*None extracted*")
        
    with col2:
        with st.container(border=True):
            st.markdown("#### ⚙️ Configured Agent Weights")
            st.write("These values define the match score weighting composition:")
            
            w_df = pd.DataFrame({
                "Component": ["Technical Fit", "Experience Fit", "Career Growth", "Behavioral Alignment", "Transferable Skills", "Cultural Fit"],
                "Weight %": [w_tech*100, w_exp*100, w_growth*100, w_behav*100, w_trans*100, w_cult*100]
            })
            fig = px.pie(w_df, names="Component", values="Weight %", hole=0.4, 
                         color_discrete_sequence=px.colors.sequential.Electric)
            fig.update_layout(plot_bgcolor="rgba(0,0,0,0)",
                              paper_bgcolor="rgba(0,0,0,0)", font_color="#FFF", height=280)
            st.plotly_chart(fig, use_container_width=True)

# ==========================================
# TAB 2: CANDIDATE RANKINGS
# ==========================================
with tab2:
    st.markdown("### 🏆 Top Ranked Matches")
    st.markdown("The top 100 candidates ranked by the **Semantic Matching Engine** ( honeypots and IT services-only profiles filtered out):")
    
    top_10 = rankings[:10]
    
    # Candidate list selector
    select_names = [f"Rank {c['rank']} | {c['candidate_data']['profile']['anonymized_name']} ({c['candidate_id']})" for c in top_10]
    selected_option = st.selectbox("Select Candidate to view DNA Profile & Explainability Card:", select_names)
    
    # Extract selection
    selected_idx = select_names.index(selected_option)
    item = top_10[selected_idx]
    cand_data = item["candidate_data"]
    profile = cand_data["profile"]
    
    col_l, col_r = st.columns([1, 1.5])
    
    with col_l:
        with st.container(border=True):
            st.markdown(f"### {profile['anonymized_name']}")
            st.markdown(f"**Current Title:** `{profile['current_title']}` at `{profile['current_company']}`")
            st.markdown(f"**Experience:** `{profile['years_of_experience']} Years` | **Location:** `{profile['location']}, {profile['country']}`")
            
            # Recommendation badge
            rec = item["recommendation"]
            if rec == "STRONG HIRE":
                st.markdown("<span class='badge badge-strong'>STRONG HIRE</span>", unsafe_allow_html=True)
            elif rec == "CONSIDER":
                st.markdown("<span class='badge badge-consider'>CONSIDER</span>", unsafe_allow_html=True)
            else:
                st.markdown("<span class='badge badge-reject'>REJECT</span>", unsafe_allow_html=True)
                
            st.markdown(f"#### Overall Score: <span class='score-circle'>{item['score']:.1f}%</span>", unsafe_allow_html=True)
            
            # Radar/Bar Chart for Candidate DNA
            dna = item["dna_profile"]
            dna_df = pd.DataFrame({
                "Dimension": ["Technical Mastery", "Career Growth", "Leadership", "Stability", "Adaptability", "Market Activity"],
                "Score": [dna["technical_mastery"], dna["career_growth"], dna["leadership"], dna["stability"], dna["adaptability"], dna["market_activity"]]
            })
            fig = px.bar(dna_df, x="Score", y="Dimension", orientation='h', range_x=[0, 100],
                         color="Score", color_continuous_scale=px.colors.sequential.Electric)
            fig.update_layout(height=250, margin=dict(l=0, r=0, t=30, b=0),
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#FFF")
            st.plotly_chart(fig, use_container_width=True)
        
    with col_r:
        with st.container(border=True):
            st.markdown("### 🔍 Explainability Card & Copilot Insights")
            
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("##### 👍 Candidate Strengths")
                for strg in item["strengths"]:
                    st.markdown(f"✓ <span style='color:#00FF90;'>{strg}</span>", unsafe_allow_html=True)
                if not item["strengths"]:
                    st.write("*None flagged*")
                    
            with c2:
                st.markdown("##### ⚠️ Mismatches & Risks")
                for weak in item["weaknesses"]:
                    st.markdown(f"⚠ <span style='color:#FF4646;'>{weak}</span>", unsafe_allow_html=True)
                if not item["weaknesses"]:
                    st.write("*None flagged*")
                    
            st.markdown("---")
            
            # Transferable Skills section
            st.markdown("##### 🔄 Transferable Capabilities")
            if item["transfer_highlights"]:
                for tf in item["transfer_highlights"]:
                    st.markdown(f"✓ `{tf}`")
            else:
                st.write("Direct keyword match available; no conversion necessary.")
                
            st.markdown("---")
            
            # Recruiter copilot interview questions
            st.markdown("##### 🎙️ Suggested Interview Focus & Questions")
            st.write("Ask the candidate to explain these specific topics:")
            for idx, topic in enumerate(item["interview_focus"], 1):
                st.write(f"{idx}. **{topic}**")

    # Top Rankings Table
    st.markdown("#### Final Ranked Top 20 Candidates List")
    table_data = []
    for c in rankings[:20]:
        table_data.append({
            "Rank": c["rank"],
            "Candidate ID": c["candidate_id"],
            "Name": c["candidate_data"]["profile"]["anonymized_name"],
            "Current Title": c["candidate_data"]["profile"]["current_title"],
            "Experience (Yrs)": c["candidate_data"]["profile"]["years_of_experience"],
            "Score": f"{c['score']:.1f}%",
            "Recommendation": c["recommendation"],
            "Hidden Gem": "🌟 Yes" if c["is_hidden_gem"] else "No"
        })
    st.dataframe(pd.DataFrame(table_data), use_container_width=True)

# ==========================================
# TAB 3: HIDDEN GEMS DISCOVERY
# ==========================================
with tab3:
    st.markdown("### 🌟 Hidden Gems Discovery Engine")
    st.markdown("These candidates lack exact must-have keywords but demonstrate high **transferability scores** in the Knowledge Graph:")
    
    hidden_gems = [c for c in rankings if c["is_hidden_gem"]][:10]
    
    if not hidden_gems:
        st.info("No candidates match the Hidden Gem threshold. All top matches have direct skill alignment.")
    else:
        for gem in hidden_gems:
            with st.expander(f"🌟 {gem['candidate_data']['profile']['anonymized_name']} ({gem['candidate_id']}) — Match Score: {gem['score']:.1f}%"):
                col1, col2 = st.columns(2)
                with col1:
                    st.write(f"**Current Title:** `{gem['candidate_data']['profile']['current_title']}`")
                    st.write(f"**Experience:** {gem['candidate_data']['profile']['years_of_experience']} Years")
                    st.write(f"**Hidden Gem Confidence:** `{gem['hidden_gem_score']:.1f}%`")
                with col2:
                    st.markdown("##### Why this candidate is a Hidden Gem:")
                    st.write("Candidate lacks direct terminology but has sister skills in the Knowledge Graph:")
                    for th in gem["transfer_highlights"]:
                        st.markdown(f"✓ **{th}**")
                
                st.write("**Summary:**", gem["candidate_data"]["profile"]["summary"])

# ==========================================
# TAB 4: PLATFORM ANALYTICS & FAIRNESS
# ==========================================
with tab4:
    st.markdown("### 📊 Platform Analytics")
    
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("#### Score Distribution")
            scores = [c["score"] for c in rankings]
            fig = px.histogram(scores, nbins=20, labels={"value": "Overall Match Score"},
                               title="Distribution of Overall Match Scores in Pool",
                               color_discrete_sequence=['#00C6FF'])
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#FFF")
            st.plotly_chart(fig, use_container_width=True)
        
    with c2:
        with st.container(border=True):
            st.markdown("#### Candidate Clustering (Tech Fit vs. Experience Fit)")
            plot_data = pd.DataFrame({
                "Name": [c["candidate_data"]["profile"]["anonymized_name"] for c in rankings[:100]],
                "Technical Fit": [c["tech_fit"] for c in rankings[:100]],
                "Experience Fit": [c["exp_fit"] for c in rankings[:100]],
                "Score": [c["score"] for c in rankings[:100]],
                "Gem": ["Hidden Gem" if c["is_hidden_gem"] else "Standard Match" for c in rankings[:100]]
            })
            fig = px.scatter(plot_data, x="Technical Fit", y="Experience Fit", color="Gem", size="Score",
                             hover_name="Name", title="Top 100 Candidates Scatter Matrix",
                             color_discrete_sequence=['#00FF90', '#0072FF'])
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#FFF")
            st.plotly_chart(fig, use_container_width=True)
        
    st.markdown("---")
    st.markdown("### ⚖️ Demographic Proxy-Free Fairness Audit")
    st.markdown("The **Fairness Agent** compares the representation of non-traditional/underrepresented categories in the top-100 selection vs. the overall pool:")
    
    # Compute fairness
    if candidates_pool_lazy is None:
        with st.spinner("Lazy loading overall candidate pool (100K) for demographics comparison..."):
            candidates_pool_lazy = load_candidates_cached()
    if not candidates_pool_lazy:
        # Fallback to pre-filtered subpool if the 464MB file is missing (e.g. in cloud deployment)
        candidates_pool_lazy = evaluated_candidates
    fair_results = fairness_agent.analyze_fairness(rankings, candidates_pool_lazy)
    
    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.markdown("#### Representation Rates (%)")
            
            rates_df = pd.DataFrame({
                "Category": ["Tier 1 Education", "Tier 3/4 Education", "Career Gaps", "Non-Traditional Path", "Service Company History"],
                "Selected (Top 100)": [fair_results["top_100_percentages"][k] for k in ["tier_1_edu", "tier_3_4_edu", "has_career_gaps", "non_traditional_path", "has_service_exp"]],
                "Overall Pool": [fair_results["overall_pool_percentages"][k] for k in ["tier_1_edu", "tier_3_4_edu", "has_career_gaps", "non_traditional_path", "has_service_exp"]]
            })
            
            fig = go.Figure()
            fig.add_trace(go.Bar(name='Selected (Top 100)', x=rates_df["Category"], y=rates_df["Selected (Top 100)"], marker_color='#00FF90'))
            fig.add_trace(go.Bar(name='Overall Pool', x=rates_df["Category"], y=rates_df["Overall Pool"], marker_color='#8C96A8'))
            fig.update_layout(barmode='group', paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#FFF", height=280)
            st.plotly_chart(fig, use_container_width=True)
        
    with col2:
        with st.container(border=True):
            st.markdown("#### Disparate Impact Ratio")
            st.write("A ratio of **1.0** indicates perfectly neutral representation. Ratios between **0.8 and 1.25** are widely considered fair (the 80% rule).")
            
            for k, name in [
                ("tier_3_4_edu", "Tier 3/4 Education"),
                ("has_career_gaps", "Career Break Tolerant"),
                ("non_traditional_path", "Non-Traditional Degrees"),
                ("has_service_exp", "IT Service to Product Transitioners")
            ]:
                val = fair_results["disparate_impact_ratios"][k]
                # Print indicator
                status = "✅ Fair Representation" if 0.8 <= val <= 1.25 else "⚠️ Slight Imbalance"
                st.metric(label=name, value=f"{val:.2f}", delta=status, delta_color="normal" if "Fair" in status else "off")

# ==========================================
# TAB 5: SYSTEM ARCHITECTURE
# ==========================================
with tab5:
    st.markdown("### 🧱 Multi-Agent Architecture Design")
    st.markdown("TalentMind AI operates as an integrated multi-agent network where each agent handles a specific stage of evaluation:")
    
    st.markdown("""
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
    """, unsafe_allow_html=True)
    
    st.info("💡 Note: To view the Mermaid flowchart, ensure your markdown viewer supports Mermaid. The platform design enforces isolation of concerns: no agent can access sensitive PII (Names, Emails, Phones) during the scoring process.")
