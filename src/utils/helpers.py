import json
import os
from datetime import datetime

# Reference date representing the "current" date of the dataset (June 2026)
DATASET_REF_DATE = datetime(2026, 6, 15)

# IT Services and Consulting firms defined as service companies in the JD
SERVICE_COMPANIES = {
    'TCS', 'Infosys', 'Wipro', 'Accenture', 'Cognizant', 
    'Capgemini', 'Tech Mahindra', 'Mindtree', 'Mphasis', 'HCL'
}

def parse_date(date_str):
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str.strip(), "%Y-%m-%d")
    except:
        return None

def detect_honeypot_reasons(cand):
    """
    Scans a candidate profile for structural or chronological contradictions (honeypot signals).
    Returns a list of reasons if anomalies are found, or an empty list if clean.
    """
    reasons = []
    
    # 1. Check for expert skills with 0 duration
    skills = cand.get("skills", [])
    expert_zero_dur_skills = [
        s.get("name") for s in skills 
        if s.get("proficiency") == "expert" and s.get("duration_months") == 0
    ]
    if len(expert_zero_dur_skills) >= 3:
        reasons.append(f"Expert in {len(expert_zero_dur_skills)} skills with 0 months: {expert_zero_dur_skills}")
        
    # 2. Check for single job date-duration mismatches
    career = cand.get("career_history", [])
    for job in career:
        start_s = job.get("start_date")
        end_s = job.get("end_date")
        dur_months = job.get("duration_months", 0)
        company = job.get("company")
        
        start_dt = parse_date(start_s)
        if start_dt:
            end_dt = parse_date(end_s) if end_s else DATASET_REF_DATE
            actual_months = (end_dt.year - start_dt.year) * 12 + (end_dt.month - start_dt.month)
            
            # Mismatch if duration claims significantly more than actual calendar months
            if abs(actual_months - dur_months) > 3:
                reasons.append(f"Job at {company}: dates show {actual_months} mos, claimed {dur_months} mos")
                
    # 3. Check for total years of experience vs career history sum mismatch
    profile = cand.get("profile", {})
    total_years_claimed = profile.get("years_of_experience", 0)
    total_months_career = sum(job.get("duration_months", 0) for job in career)
    total_years_career = total_months_career / 12.0
    
    if abs(total_years_claimed - total_years_career) > 3.0:
        reasons.append(f"Profile claims {total_years_claimed} yrs of exp, but career history sum is {total_years_career:.1f} yrs")
        
    # 4. Check for education start/end year reversals
    education = cand.get("education", [])
    for edu in education:
        sy = edu.get("start_year")
        ey = edu.get("end_year")
        if sy and ey and sy > ey:
            reasons.append(f"Education at {edu.get('institution')}: start_year {sy} > end_year {ey}")
            
    return reasons

def is_honeypot(cand):
    return len(detect_honeypot_reasons(cand)) > 0

def is_service_only(cand):
    """
    Checks if a candidate has ONLY worked at consulting or services companies.
    """
    career = cand.get("career_history", [])
    if not career:
        return False
    
    companies = [job.get("company", "").strip() for job in career if job.get("company")]
    if not companies:
        return False
        
    return all(comp in SERVICE_COMPANIES for comp in companies)

def detect_title_chaser_status(cand):
    """
    Title-chasers switcher companies frequently (average tenure < 18 months).
    Returns (is_title_chaser, avg_tenure_months).
    """
    career = cand.get("career_history", [])
    if not career or len(career) <= 1:
        return False, 0.0
        
    durations = [job.get("duration_months", 0) for job in career]
    total_months = sum(durations)
    avg_tenure = total_months / len(career)
    
    return avg_tenure < 18.0, avg_tenure

def detect_architect_no_code(cand):
    """
    Detects if a senior engineer has transitioned entirely into architecture/management
    and has not written production code in the last 18 months.
    """
    career = cand.get("career_history", [])
    if not career:
        return False
        
    # Look at the most recent job
    current_job = career[0]
    title = current_job.get("title", "").lower()
    description = current_job.get("description", "").lower()
    duration = current_job.get("duration_months", 0)
    
    # Check if the title is management/architecture and the role has lasted > 18 months
    lead_keywords = ['architect', 'lead', 'manager', 'director', 'vp', 'head']
    is_lead = any(kw in title for kw in lead_keywords)
    
    # Check if description mentions lack of coding
    no_code_phrases = [
        "haven't done much application development",
        "no longer write code",
        "moved into architecture",
        "focus on design rather than coding",
        "stopped writing production code"
    ]
    explicit_no_code = any(phrase in description for phrase in no_code_phrases)
    
    if is_lead and duration >= 18 and (explicit_no_code or "development" not in description and "coding" not in description and "writing" not in description):
        return True
        
    return False
