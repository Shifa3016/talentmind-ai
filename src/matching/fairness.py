import pandas as pd
import numpy as np

class FairnessAgent:
    def __init__(self):
        pass

    def detect_career_gaps(self, career):
        """
        Detects if a candidate has career gaps of > 6 months between jobs.
        """
        if not career or len(career) <= 1:
            return False
            
        gaps = 0
        from datetime import datetime
        for i in range(len(career) - 1):
            later_job_start_s = career[i].get("start_date")
            earlier_job_end_s = career[i+1].get("end_date")
            
            if later_job_start_s and earlier_job_end_s:
                try:
                    later_start = datetime.strptime(later_job_start_s.strip(), "%Y-%m-%d")
                    earlier_end = datetime.strptime(earlier_job_end_s.strip(), "%Y-%m-%d")
                    gap_days = (later_start - earlier_end).days
                    if gap_days > 180: # > 6 months gap
                        gaps += 1
                except:
                    pass
        return gaps > 0

    def is_non_traditional_path(self, education):
        """
        Checks if candidate has a non-CS/IT degree (e.g., Mechanical, Civil, MBA, Arts).
        """
        if not education:
            return True # No education listed could indicate non-traditional/self-taught
            
        cs_keywords = ['computer', 'software', 'information technology', 'it', 'data science', 'artificial intelligence', 'machine learning', 'b.sc cs', 'm.sc cs']
        has_cs_degree = False
        for edu in education:
            field = edu.get("field_of_study", "").lower()
            degree = edu.get("degree", "").lower()
            
            if any(kw in field for kw in cs_keywords) or any(kw in degree for kw in cs_keywords):
                has_cs_degree = True
                break
                
        return not has_cs_degree

    def analyze_fairness(self, ranked_candidates, overall_candidates):
        """
        Audits selection fairness between the selected top-100 candidates and the overall candidate pool.
        """
        top_100 = ranked_candidates[:100]
        
        # 1. Helper function to extract flags
        def extract_flags(cand_list):
            metrics = {
                "tier_1_edu": 0,
                "tier_3_4_edu": 0,
                "has_career_gaps": 0,
                "non_traditional_path": 0,
                "has_service_exp": 0,
                "is_hidden_gem": 0
            }
            
            for c in cand_list:
                # If candidate is a dict returned by ranking engine, extract candidate_data
                data = c.get("candidate_data", c) if isinstance(c, dict) else c
                
                # Check edu tier
                edu = data.get("education", [])
                tiers = [e.get("tier", "unknown") for e in edu]
                if 'tier_1' in tiers:
                    metrics["tier_1_edu"] += 1
                if 'tier_3' in tiers or 'tier_4' in tiers:
                    metrics["tier_3_4_edu"] += 1
                    
                # Check gaps
                if self.detect_career_gaps(data.get("career_history", [])):
                    metrics["has_career_gaps"] += 1
                    
                # Check non-traditional
                if self.is_non_traditional_path(edu):
                    metrics["non_traditional_path"] += 1
                    
                # Check service company history (worked at least at one service company)
                career = data.get("career_history", [])
                companies = [j.get("company", "") for j in career]
                service_companies = {'TCS', 'Infosys', 'Wipro', 'Accenture', 'Cognizant', 'Capgemini', 'Tech Mahindra', 'Mindtree', 'Mphasis', 'HCL'}
                if any(comp in service_companies for comp in companies):
                    metrics["has_service_exp"] += 1
                    
                # Check hidden gem (only exists in ranked_candidates list dict)
                if isinstance(c, dict) and c.get("is_hidden_gem", False):
                    metrics["is_hidden_gem"] += 1
                    
            # Normalize to percentages
            n = len(cand_list)
            for k in metrics.keys():
                metrics[k] = (metrics[k] / n) * 100.0 if n > 0 else 0.0
            return metrics

        top_metrics = extract_flags(top_100)
        overall_metrics = extract_flags(overall_candidates)
        
        # Calculate disparate impact ratios (selection rate top 100 / selection rate overall)
        # Goal: Disparate Impact close to 1.0 indicates neutral selection.
        di_ratios = {}
        for key in top_metrics.keys():
            top_rate = top_metrics[key]
            overall_rate = overall_metrics[key]
            if overall_rate > 0:
                di_ratios[key] = top_rate / overall_rate
            else:
                di_ratios[key] = 1.0

        return {
            "top_100_percentages": top_metrics,
            "overall_pool_percentages": overall_metrics,
            "disparate_impact_ratios": di_ratios,
            "hidden_gems_in_top_100": sum(1 for c in top_100 if c.get("is_hidden_gem", False))
        }
