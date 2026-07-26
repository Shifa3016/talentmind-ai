import os
import re
import numpy as np
import pandas as pd
from datetime import datetime
from sentence_transformers import SentenceTransformer
from src.utils.helpers import is_honeypot, is_service_only, detect_title_chaser_status, detect_architect_no_code
from src.agents.candidate_agent import CandidateDNAAgent
from src.agents.job_agent import JobUnderstandingAgent

# Knowledge Graph mapping for skills transferability
KNOWLEDGE_GRAPH = {
    'retrieval': {
        'faiss', 'ann search', 'elasticsearch', 'opensearch', 'vector search', 
        'dense retrieval', 'milvus', 'qdrant', 'hybrid retrieval', 'bm25', 
        'information retrieval', 'indexing', 'recommendation systems', 'collaborative filtering', 'hybrid search'
    },
    'nlp': {
        'transformers', 'bert', 'embeddings', 'sbert', 'sentence-transformers', 
        'nlp', 'text generation', 'llms', 'rag', 'spacy', 'nltk', 'gpt', 'claude', 
        'langchain', 'speech recognition', 'tts', 'image classification'
    },
    'mlops': {
        'mlflow', 'mlops', 'kubeflow', 'dvc', 'weights & biases', 'sagemaker', 
        'docker', 'kubernetes', 'triton', 'ci/cd', 'git', 'terraform', 'aws', 'gcp', 'azure'
    },
    'deep_learning': {
        'pytorch', 'tensorflow', 'keras', 'backpropagation', 'gradient descent', 
        'cnns', 'rnns', 'neural networks', 'gans', 'yolo', 'reinforcement learning', 'diffusion models'
    },
    'data_science': {
        'pandas', 'numpy', 'scikit-learn', 'xgboost', 'lightgbm', 'matplotlib', 
        'seaborn', 'statsmodels', 'sql', 'data cleaning', 'analytics'
    }
}

class SemanticMatchingEngine:
    def __init__(self, model_path=None):
        self.dna_agent = CandidateDNAAgent()
        self.job_agent = JobUnderstandingAgent()
        
        # Load local Sentence Transformer offline if it exists, otherwise fallback to online download
        if model_path is None:
            model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'models', 'all-MiniLM-L6-v2')
            
        if os.path.exists(model_path):
            print(f"Loading local Sentence Transformer model from: {model_path}")
            self.model = SentenceTransformer(model_path)
        else:
            print("Local model path not found. Downloading 'all-MiniLM-L6-v2' from Hugging Face...")
            self.model = SentenceTransformer('all-MiniLM-L6-v2')

    def pre_filter_candidates(self, candidates_iter):
        """
        Fast heuristic filter to narrow candidate pool from 100K to top-N high-quality candidates.
        Excludes:
        1. Honeypots (0% acceptance goal)
        2. IT Services-only career histories (consulting filter)
        3. Experience under 4 years (to match the senior profile)
        4. Blacklisted current titles (non-technical and unrelated developer roles)
        5. Candidates without at least one core AI/ML/Retrieval skill with >= 12 months of active experience
        """
        filtered_candidates = []
        skipped_honeypot = 0
        skipped_service = 0
        skipped_exp = 0
        skipped_keyword = 0
        
        blacklist_titles = {
            # Non-tech roles
            'Mechanical Engineer', 'HR Manager', 'Content Writer', 'Business Analyst', 
            'Sales Executive', 'Customer Support', 'Accountant', 'Civil Engineer', 
            'Graphic Designer', 'Operations Manager', 'Project Manager', 'Marketing Manager',
            # Highly unrelated tech roles for AI/ML Research role
            'Frontend Engineer', 'Mobile Developer', 'QA Engineer', 'Java Developer', 
            '.NET Developer', 'Customer Support Specialist', 'DevOps Engineer', 
            'Full Stack Developer', 'Cloud Engineer', 'Data Analyst'
        }
        
        # Core AI/ML skills we want candidates to have active experience in
        core_ai_skills = {
            'sentence-transformers', 'embeddings', 'vector databases', 'faiss', 
            'elasticsearch', 'information retrieval', 'rag', 'nlp', 'pytorch', 
            'tensorflow', 'learning-to-rank', 'xgboost', 'mlflow', 'mlops', 
            'hybrid search', 'dense retrieval', 'deep learning', 'transformers', 'sbert'
        }
        
        for cand in candidates_iter:
            # 1. Filter out honeypots
            if is_honeypot(cand):
                skipped_honeypot += 1
                continue
                
            # 2. Filter out service company only profiles
            if is_service_only(cand):
                skipped_service += 1
                continue
                
            # 3. Filter by experience (JD target is 5-9 years, so >= 4.0 years is safe)
            profile = cand.get("profile", {})
            exp = profile.get("years_of_experience", 0)
            if exp < 4.0:
                skipped_exp += 1
                continue
                
            # 4. Filter by title and skill checks
            current_title = profile.get("current_title", "")
            
            # Exclude blacklist
            if current_title in blacklist_titles:
                skipped_keyword += 1
                continue
                
            # Verify candidate has at least one core AI skill with actual usage (>= 12 months)
            skills = cand.get("skills", [])
            has_active_ai_skill = False
            for s in skills:
                s_name = s.get("name", "").lower()
                s_dur = s.get("duration_months", 0)
                if s_dur >= 12 and (s_name in core_ai_skills or any(kw in s_name for kw in ['nlp', 'search', 'retrieval', 'learning model', 'embedding', 'vector'])):
                    has_active_ai_skill = True
                    break
                    
            if not has_active_ai_skill:
                skipped_keyword += 1
                continue
                
            filtered_candidates.append(cand)
            
        print(f"Pre-filter Summary:")
        print(f"  Filtered Pool Size: {len(filtered_candidates)}")
        print(f"  Skipped Honeypots: {skipped_honeypot}")
        print(f"  Skipped Service-Only: {skipped_service}")
        print(f"  Skipped Experience (< 4 yrs): {skipped_exp}")
        print(f"  Skipped Unrelated Roles: {skipped_keyword}")
        
        return filtered_candidates

    def calculate_transferability(self, candidate_skills, job_skills):
        """
        Transferable Skill Agent:
        Finds missing job skills in the candidate's profile, looks them up in the
        Knowledge Graph, and checks if the candidate has sibling skills in the same category.
        Returns:
          - average transferability score (0-100)
          - dictionary of missing_skill -> best_transferable_match
        """
        cand_skills_lower = {s.lower() for s in candidate_skills}
        missing_skills = [js.lower() for js in job_skills if js.lower() not in cand_skills_lower]
        
        if not missing_skills:
            return 100.0, {}
            
        transfer_matches = {}
        total_transfer_score = 0.0
        
        for m_skill in missing_skills:
            # Find category of missing skill in KG
            found_cat = None
            for cat, skill_set in KNOWLEDGE_GRAPH.items():
                if m_skill in skill_set:
                    found_cat = cat
                    break
                    
            if found_cat:
                # Find candidate skills in the same category
                siblings_in_profile = [cs for cs in cand_skills_lower if cs in KNOWLEDGE_GRAPH[found_cat]]
                if siblings_in_profile:
                    # Score matches: 80% baseline if they have siblings, plus booster for more siblings
                    match_score = min(80.0 + 5.0 * len(siblings_in_profile), 95.0)
                    transfer_matches[m_skill] = {
                        "score": match_score,
                        "siblings": siblings_in_profile[:3] # Show up to 3 transferable skills
                    }
                    total_transfer_score += match_score
                else:
                    transfer_matches[m_skill] = {"score": 30.0, "siblings": []} # Low match
                    total_transfer_score += 30.0
            else:
                transfer_matches[m_skill] = {"score": 0.0, "siblings": []} # No group
                total_transfer_score += 0.0
                
        avg_score = total_transfer_score / len(missing_skills)
        return avg_score, transfer_matches

    def rank_candidates(self, candidates, jd_text, weights=None):
        """
        Weighted Scoring Pipeline:
        Combines semantic matching, experience fit, career growth, behavioral alignment,
        transferable skills, and cultural alignment.
        """
        if weights is None:
            weights = {
                "tech_fit": 0.40,
                "exp_fit": 0.20,
                "growth_fit": 0.15,
                "behavioral_fit": 0.10,
                "transferable_fit": 0.10,
                "cultural_fit": 0.05
            }
            
        # Parse the Job Description dynamically
        job_dna = self.job_agent.parse_job_description(jd_text)
        
        # 1. Compute dynamic Sentence Transformer embeddings
        # Generate text representations of candidates
        cand_texts = []
        for c in candidates:
            profile = c.get("profile", {})
            skills_str = ", ".join([s.get("name", "") for s in c.get("skills", [])])
            career_desc = " ".join([job.get("description", "") for job in c.get("career_history", [])])
            
            # Weighted text combining summary, current title, skills, and career history
            cand_text = f"Title: {profile.get('current_title', '')} | Summary: {profile.get('summary', '')} | Skills: {skills_str} | Career: {career_desc}"
            cand_texts.append(cand_text)
            
        print("Encoding Job Description...")
        jd_emb = self.model.encode(jd_text, convert_to_tensor=True)
        
        print(f"Encoding {len(cand_texts)} candidate profiles offline...")
        cand_embs = self.model.encode(cand_texts, convert_to_tensor=True)
        self.last_cand_embs = cand_embs.cpu().numpy()
        
        # Compute cosine similarities
        import torch
        cos_scores = torch.nn.functional.cosine_similarity(jd_emb, cand_embs).cpu().numpy()
        
        # Scale similarities from [-1, 1] to [0, 100]
        semantic_scores = (cos_scores + 1.0) / 2.0 * 100.0
        
        ranked_results = []
        
        for idx, cand in enumerate(candidates):
            cand_id = cand.get("candidate_id")
            profile = cand.get("profile", {})
            career = cand.get("career_history", [])
            skills = cand.get("skills", [])
            signals = cand.get("redrob_signals", {})
            
            cand_skills_list = [s.get("name", "") for s in skills]
            
            # --- A. Technical Fit Score (40%) ---
            # Combines semantic match and skill overlap
            semantic_score = semantic_scores[idx]
            
            job_must_skills = job_dna.get("must_have_skills", [])
            direct_overlap = 0
            if job_must_skills:
                direct_overlap = sum(1 for js in job_must_skills if js.lower() in [cs.lower() for cs in cand_skills_list])
                overlap_ratio = (direct_overlap / len(job_must_skills)) * 100.0
            else:
                overlap_ratio = 80.0 # Default
                
            tech_fit_score = semantic_score * 0.60 + overlap_ratio * 0.40
            
            # --- B. Experience Fit Score (20%) ---
            # Ideal exp matches parsed exp requirements
            exp = profile.get("years_of_experience", 0)
            target_min = job_dna.get("min_experience", 5.0)
            target_max = job_dna.get("max_experience", 9.0)
            
            if target_min <= exp <= target_max:
                exp_score = 100.0
            elif exp < target_min:
                # Linear penalty down to 0
                exp_score = max(0.0, 100.0 - (target_min - exp) * 20.0)
            else:
                # Linear penalty for overqualification
                exp_score = max(0.0, 100.0 - (exp - target_max) * 8.0)
                
            # --- C. Career Growth Score (15%) ---
            # From Candidate DNA Agent
            dna = self.dna_agent.generate_dna_profile(cand)
            growth_score = dna["career_growth"]
            
            # Apply down-weights/penalties
            # Title chasers penalty (-15 points)
            is_chaser, avg_tenure = detect_title_chaser_status(cand)
            if is_chaser:
                growth_score = max(0.0, growth_score - 15.0)
                
            # Architect with no code penalty (-30 points)
            if detect_architect_no_code(cand):
                growth_score = max(0.0, growth_score - 30.0)
                
            # --- D. Behavioral Alignment Score (10%) ---
            # From Candidate DNA Agent
            behavior_score = dna["market_activity"]
            
            # Down-weight if recruiter response rate is low (e.g. < 10% gets penalty)
            resp_rate = signals.get("recruiter_response_rate", 1.0)
            if resp_rate < 0.10:
                behavior_score = max(0.0, behavior_score - 20.0)
                
            # --- E. Transferable Skills Score (10%) ---
            transfer_score, transfer_details = self.calculate_transferability(cand_skills_list, job_must_skills)
            
            # --- F. Cultural Alignment Score (5%) ---
            cultural_score = 50.0 # Base
            
            # Noida/Pune office proximity
            loc_pref = [loc.lower() for loc in job_dna.get("locations", [])]
            cand_location = profile.get("location", "").lower()
            cand_country = profile.get("country", "").lower()
            
            is_local = any(loc in cand_location for loc in loc_pref)
            if is_local:
                cultural_score += 30.0
            elif signals.get("willing_to_relocate", False):
                cultural_score += 15.0
                
            # Notice period check (shorter notice period gets boost)
            notice = signals.get("notice_period_days", 90)
            if notice <= 30:
                cultural_score += 20.0
            elif notice <= 60:
                cultural_score += 10.0
                
            cultural_score = min(cultural_score, 100.0)
            
            # --- Composite Score ---
            composite_score = (
                tech_fit_score * weights["tech_fit"] +
                exp_score * weights["exp_fit"] +
                growth_score * weights["growth_fit"] +
                behavior_score * weights["behavioral_fit"] +
                transfer_score * weights["transferable_fit"] +
                cultural_score * weights["cultural_fit"]
            )
            
            # --- Hidden Gem Metrics ---
            # High transferability score, but low direct keyword overlap ratio
            hidden_gem_confidence = 0.0
            is_hidden_gem = False
            if overlap_ratio < 40.0 and transfer_score >= 70.0:
                is_hidden_gem = True
                # Confidence grows with higher transfer score and higher semantic similarity
                hidden_gem_confidence = (transfer_score * 0.60 + semantic_score * 0.40)
            
            # Explainability: Generate Recruiter-Friendly Insights
            recommendation = "REJECT"
            if composite_score >= 82.0:
                recommendation = "STRONG HIRE"
            elif composite_score >= 65.0:
                recommendation = "CONSIDER"
                
            # Compile strengths & weaknesses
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
            if is_chaser:
                weaknesses.append("Frequent job switching (average tenure < 18 mos)")
            if notice > 60:
                weaknesses.append(f"Long notice period ({notice} days)")
            if not is_local and not signals.get("willing_to_relocate", False):
                weaknesses.append("Located outside target office regions and unwilling to relocate")
                
            # Transferable highlights
            trans_highlights = []
            for missing_s, info in transfer_details.items():
                if info["score"] >= 80.0 and info["siblings"]:
                    trans_highlights.append(f"Missing '{missing_s}' but has strong '{', '.join(info['siblings'])}'")
            
            # Interview questions focus
            interview_focus = []
            if transfer_details:
                # Suggest asking about the siblings of their strongest transferable skill
                sorted_trans = sorted(transfer_details.items(), key=lambda x: x[1]["score"], reverse=True)
                for missing_s, info in sorted_trans[:3]:
                    if info["siblings"]:
                        interview_focus.append(f"ANN Search/Retrieval using {info['siblings'][0]}")
            if not interview_focus:
                interview_focus = ["Design of embedding pipelines", "Semantic retrieval scaling", "NDCG evaluation metrics"]
                
            # Build Reasoning string (short version for CSV, detailed for dashboard)
            reasoning_summary = f"{profile.get('current_title', 'Engineer')} with {exp:.1f} yrs exp. Tech Match: {tech_fit_score:.1f}%. Growth: {growth_score:.1f}%."
            if is_hidden_gem:
                reasoning_summary += f" [Hidden Gem: {hidden_gem_confidence:.1f}% Transferable Match]"
                
            ranked_results.append({
                "candidate_id": cand_id,
                "score": composite_score,
                "semantic_score": semantic_score,
                "tech_fit": tech_fit_score,
                "exp_fit": exp_score,
                "growth_fit": growth_score,
                "behavioral_fit": behavior_score,
                "transferable_fit": transfer_score,
                "cultural_fit": cultural_score,
                "is_hidden_gem": is_hidden_gem,
                "hidden_gem_score": hidden_gem_confidence,
                "recommendation": recommendation,
                "strengths": strengths,
                "weaknesses": weaknesses,
                "transfer_highlights": trans_highlights,
                "interview_focus": interview_focus,
                "reasoning_summary": reasoning_summary,
                "candidate_data": cand,
                "dna_profile": dna
            })
            
        # Sort candidates: higher score first. Tie-break: candidate_id ascending
        ranked_results.sort(key=lambda x: (-x["score"], x["candidate_id"]))
        
        # Assign ranks
        for rank_idx, res in enumerate(ranked_results):
            res["rank"] = rank_idx + 1
            
        return ranked_results
