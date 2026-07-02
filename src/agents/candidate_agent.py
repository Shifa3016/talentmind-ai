from src.utils.helpers import detect_title_chaser_status, detect_architect_no_code

class CandidateDNAAgent:
    def __init__(self):
        pass

    def generate_dna_profile(self, cand):
        """
        Processes a candidate record and computes a structured Candidate DNA Profile.
        Returns a dict of scores (0-100) and signals.
        """
        profile = cand.get("profile", {})
        career = cand.get("career_history", [])
        skills = cand.get("skills", [])
        signals = cand.get("redrob_signals", {})
        
        # --- 1. Technical Mastery (0-100) ---
        # Based on number of skills, their proficiency, and endorsements.
        tech_score = 0
        if skills:
            skill_weights = {'beginner': 1, 'intermediate': 2, 'advanced': 3, 'expert': 4}
            total_weight = 0
            for s in skills:
                prof = s.get("proficiency", "beginner")
                weight = skill_weights.get(prof, 1)
                
                # Add endorsements booster
                endorsements = s.get("endorsements", 0)
                boost = min(endorsements / 10.0, 1.0) # Up to +1 weight boost
                
                # Add duration booster
                duration = s.get("duration_months", 0)
                dur_boost = min(duration / 24.0, 1.0) # Up to +1 weight boost
                
                total_weight += weight + boost + dur_boost
                
            # Normalize to 0-100 scale (assume 40+ points is top-tier)
            tech_score = min(int((total_weight / 45.0) * 100), 100)
        else:
            tech_score = 0

        # --- 2. Career Growth (0-100) ---
        # Based on years of experience, promotion indicators, company size scaling.
        growth_score = 50 # Base score
        years_exp = profile.get("years_of_experience", 0)
        
        # Boost for experience (optimal 6-8 years gets highest, too senior or too junior slightly less)
        if 5.0 <= years_exp <= 9.0:
            growth_score += 15
        elif 9.0 < years_exp <= 12.0:
            growth_score += 10
        elif years_exp > 12.0:
            growth_score += 5
            
        # Detect promotions in titles (going from junior/mid to senior/lead)
        titles = [job.get("title", "").lower() for job in career if job.get("title")]
        has_promo = False
        for i in range(len(titles) - 1):
            earlier_job = titles[i+1]
            later_job = titles[i]
            # Simple promotion detection: "senior" or "lead" in later job but not in earlier
            if ('senior' in later_job or 'lead' in later_job) and not ('senior' in earlier_job or 'lead' in earlier_job):
                has_promo = True
                break
        if has_promo:
            growth_score += 15
            
        # Boost if candidate worked at tier-1 product companies (Google, Meta, Stark, Wayne, Initech, swat, swarm, Swiggy)
        product_companies = {'Google', 'Meta', 'Netflix', 'Amazon', 'Apple', 'Microsoft', 'Uber', 'Salesforce', 'Swiggy', 'Paytm', 'Swiggy', 'Razorpay', 'CRED'}
        worked_at_product = any(job.get("company") in product_companies for job in career)
        if worked_at_product:
            growth_score += 15
            
        growth_score = min(growth_score, 100)

        # --- 3. Leadership (0-100) ---
        # Based on roles like Team Lead, Architect, Manager, or explicit mentoring keywords
        leadership_score = 0
        lead_keywords = ['lead', 'architect', 'manager', 'director', 'vp', 'head', 'coordinator', 'founder', 'cto']
        has_lead_title = any(any(kw in t for kw in lead_keywords) for t in titles)
        
        mentoring_desc = any(
            any(w in job.get("description", "").lower() for w in ['mentoring', 'mentor', 'led a team', 'managed a team', 'hired', 'coached'])
            for job in career
        )
        
        if has_lead_title:
            leadership_score += 50
        if mentoring_desc:
            leadership_score += 40
            
        # Education degree like Ph.D or MBA also indicates research/biz leadership potential
        edu = cand.get("education", [])
        has_advanced_degree = any(e.get("degree", "").lower() in ['ph.d', 'phd', 'mba'] for e in edu)
        if has_advanced_degree:
            leadership_score += 10
            
        leadership_score = min(leadership_score, 100)

        # --- 4. Stability (0-100) ---
        # Average company tenure
        is_chaser, avg_tenure = detect_title_chaser_status(cand)
        stability_score = 100
        if avg_tenure > 0:
            # Tenure of 48 months (4 years) is 100, 12 months is 25
            stability_score = min(int((avg_tenure / 48.0) * 100), 100)
            if is_chaser:
                stability_score = min(stability_score, 45) # Cap stability for title chasers
        else:
            stability_score = 80 # Default if single job

        # --- 5. Adaptability (0-100) ---
        # Measured by diversity of skills across domains, and multi-disciplinary experience
        adaptability_score = 50 # Base
        
        # Skill count boost
        if len(skills) > 10:
            adaptability_score += 15
        elif len(skills) > 5:
            adaptability_score += 10
            
        # Different industries worked in
        industries = {job.get("industry") for job in career if job.get("industry")}
        if len(industries) >= 3:
            adaptability_score += 20
        elif len(industries) == 2:
            adaptability_score += 10
            
        # Willingness to relocate & remote/hybrid work preference boost adaptability
        if signals.get("willing_to_relocate", False):
            adaptability_score += 10
        if signals.get("preferred_work_mode") == 'flexible':
            adaptability_score += 5
            
        adaptability_score = min(adaptability_score, 100)

        # --- 6. Market Activity (0-100) ---
        # Based on platform signals
        activity_score = 0
        
        # Recruiter response rate (0.0 to 1.0) -> maps up to 30 points
        resp_rate = signals.get("recruiter_response_rate", 0)
        activity_score += int(resp_rate * 30)
        
        # Last active date: within 30 days = 20, 90 days = 10, >180 days = 0
        last_active_s = signals.get("last_active_date")
        if last_active_s:
            try:
                active_dt = datetime.strptime(last_active_s, "%Y-%m-%d")
                days_since_active = (DATASET_REF_DATE - active_dt).days
                if days_since_active <= 30:
                    activity_score += 20
                elif days_since_active <= 90:
                    activity_score += 10
            except:
                pass
                
        # Open to work flag -> +15 points
        if signals.get("open_to_work_flag", False):
            activity_score += 15
            
        # GitHub activity score (0 to 100) -> maps up to 20 points
        github = signals.get("github_activity_score", -1)
        if github > 0:
            activity_score += int((github / 100.0) * 20)
            
        # Saved by recruiters / profile views
        saved = signals.get("saved_by_recruiters_30d", 0)
        if saved > 5:
            activity_score += 15
        elif saved > 0:
            activity_score += 10
            
        activity_score = min(activity_score, 100)

        return {
            "technical_mastery": tech_score,
            "career_growth": growth_score,
            "leadership": leadership_score,
            "stability": stability_score,
            "adaptability": adaptability_score,
            "market_activity": activity_score
        }
