import re

# Dictionary of known technical skills to check against the JD
KNOWN_TECH_SKILLS = {
    # retrieval
    'faiss': ['faiss'], 'ann search': ['ann search', 'ann retrieval'], 'elasticsearch': ['elasticsearch', 'elastic search'],
    'opensearch': ['opensearch', 'open search'], 'vector search': ['vector search', 'vector search engine'],
    'dense retrieval': ['dense retrieval'], 'milvus': ['milvus'], 'qdrant': ['qdrant'], 
    'hybrid retrieval': ['hybrid retrieval'], 'bm25': ['bm25'], 'information retrieval': ['information retrieval'],
    'indexing': ['indexing'], 'recommendation systems': ['recommendation systems', 'recsys'],
    'collaborative filtering': ['collaborative filtering'], 'hybrid search': ['hybrid search'],
    # nlp
    'transformers': ['transformers', 'transformer'], 'bert': ['bert'], 'embeddings': ['embeddings', 'embedding'],
    'sbert': ['sbert'], 'sentence-transformers': ['sentence-transformers', 'sentence transformers'],
    'nlp': ['nlp', 'natural language processing'], 'text generation': ['text generation'],
    'llms': ['llm', 'llms', 'large language models'], 'rag': ['rag', 'retrieval-augmented generation', 'retrieval augmented generation'],
    'spacy': ['spacy'], 'nltk': ['nltk'], 'gpt': ['gpt', 'gpt-4', 'chatgpt'], 'claude': ['claude'],
    'langchain': ['langchain'], 'speech recognition': ['speech recognition'], 'tts': ['tts', 'text-to-speech'],
    'image classification': ['image classification'],
    # mlops
    'mlflow': ['mlflow'], 'mlops': ['mlops'], 'kubeflow': ['kubeflow'], 'dvc': ['dvc'],
    'weights & biases': ['weights & biases', 'wandb'], 'sagemaker': ['sagemaker'],
    'docker': ['docker'], 'kubernetes': ['kubernetes', 'k8s'], 'triton': ['triton', 'triton inference server'],
    'ci/cd': ['ci/cd', 'cicd'], 'git': ['git'], 'terraform': ['terraform'], 'aws': ['aws'], 'gcp': ['gcp'], 'azure': ['azure'],
    # deep learning
    'pytorch': ['pytorch'], 'tensorflow': ['tensorflow'], 'keras': ['keras'], 'backpropagation': ['backpropagation'],
    'gradient descent': ['gradient descent'], 'cnns': ['cnn', 'cnns'], 'rnns': ['rnn', 'rnns'],
    'neural networks': ['neural network', 'neural networks'], 'gans': ['gan', 'gans'], 'yolo': ['yolo'],
    'reinforcement learning': ['reinforcement learning'], 'diffusion models': ['diffusion models', 'diffusion model'],
    # data science
    'pandas': ['pandas'], 'numpy': ['numpy'], 'scikit-learn': ['scikit-learn', 'sklearn'], 'xgboost': ['xgboost'],
    'lightgbm': ['lightgbm'], 'matplotlib': ['matplotlib'], 'seaborn': ['seaborn'], 'statsmodels': ['statsmodels'],
    'sql': ['sql'], 'data cleaning': ['data cleaning'], 'analytics': ['analytics']
}

# Dictionary of soft skills
KNOWN_SOFT_SKILLS = {
    'leadership': ['leadership', 'mentoring', 'mentor', 'lead', 'team lead', 'managing'],
    'communication': ['communication', 'write', 'writing', 'articulate', 'presentation'],
    'adaptability': ['adaptability', 'adaptable', 'fast-paced', 'startup', 'dynamic'],
    'problem solving': ['problem solving', 'analytical', 'troubleshoot', 'debugging'],
    'collaboration': ['collaboration', 'collaborative', 'team player', 'cross-functional']
}

# Known locations
KNOWN_LOCATIONS = ['noida', 'pune', 'delhi ncr', 'delhi', 'mumbai', 'hyderabad', 'bengaluru', 'bangalore']

# Known education levels
KNOWN_EDUCATION = {
    'phd': ['ph.d', 'phd', 'doctorate'],
    'mtech': ['m.tech', 'mtech', 'master of technology'],
    'ms': ['ms', 'm.s.', 'masters', 'master of science', 'master\'s'],
    'btech': ['b.tech', 'btech', 'bachelor of technology'],
    'bs': ['bs', 'b.s.', 'bachelors', 'bachelor of science', 'bachelor\'s'],
    'mba': ['mba', 'm.b.a.']
}

class JobUnderstandingAgent:
    def __init__(self):
        pass

    def parse_job_description(self, jd_text):
        """
        Dynamically parses a job description text and extracts structured requirements.
        """
        if not jd_text:
            return {}
            
        jd_lower = jd_text.lower()
        
        # 1. Extract Experience requirements (e.g. 5-9 years, 5+ years)
        min_exp = 0
        max_exp = 50
        
        # Match "X-Y years", "X to Y years", "X - Y years"
        range_match = re.search(r'\b(\d+)\s*(?:-|to)\s*(\d+)\s*(?:years|yrs)\b', jd_lower)
        if range_match:
            min_exp = float(range_match.group(1))
            max_exp = float(range_match.group(2))
        else:
            # Match "X+ years", "X+ yrs", "at least X years"
            plus_match = re.search(r'\b(\d+)\s*\+\s*(?:years|yrs)\b', jd_lower)
            if plus_match:
                min_exp = float(plus_match.group(1))
                max_exp = min_exp + 10.0
            else:
                at_least_match = re.search(r'at least\s*(\d+)\s*(?:years|yrs)\b', jd_lower)
                if at_least_match:
                    min_exp = float(at_least_match.group(1))
                    max_exp = min_exp + 10.0
        
        # 2. Extract technical skills (core vs nice-to-have based on context sentences)
        must_have_skills = set()
        nice_to_have_skills = set()
        
        # Identify sentences containing requirement indicators
        sentences = re.split(r'[.!?\n]', jd_lower)
        must_have_indicators = ['must have', 'required', 'essential', 'absolutely need', 'strong experience with', 'hands-on experience', 'solid understanding']
        nice_to_have_indicators = ['nice to have', 'preferred', 'plus', 'bonus', 'like you to have', 'desirable', 'familiarity with', 'exposure to']
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
                
            # Find which skills are mentioned in this sentence
            found_skills = []
            for skill_name, aliases in KNOWN_TECH_SKILLS.items():
                if any(re.search(r'\b' + re.escape(alias) + r'\b', sentence) for alias in aliases):
                    found_skills.append(skill_name)
            
            # Classify as must-have or nice-to-have
            is_must = any(ind in sentence for ind in must_have_indicators)
            is_nice = any(ind in sentence for ind in nice_to_have_indicators)
            
            for f_skill in found_skills:
                if is_nice:
                    nice_to_have_skills.add(f_skill)
                elif is_must:
                    must_have_skills.add(f_skill)
                else:
                    # Default heuristic: if not explicitly marked, assume must-have
                    must_have_skills.add(f_skill)
        
        # Clean overlaps: nice-to-have shouldn't contain must-have
        nice_to_have_skills = nice_to_have_skills - must_have_skills
        
        if not must_have_skills and not nice_to_have_skills:
            # Fallback scan of the entire text if sentence splits didn't work
            for skill_name, aliases in KNOWN_TECH_SKILLS.items():
                if any(re.search(r'\b' + re.escape(alias) + r'\b', jd_lower) for alias in aliases):
                    must_have_skills.add(skill_name)
                    
        # 3. Extract seniority
        seniority = 'Mid'
        if any(w in jd_lower for w in ['senior', 'sr.']):
            seniority = 'Senior'
        if any(w in jd_lower for w in ['lead', 'principal', 'staff', 'director']):
            seniority = 'Lead/Principal'
        if any(w in jd_lower for w in ['junior', 'jr.', 'entry-level', 'freshman']):
            seniority = 'Junior'
            
        # 4. Extract Leadership requirements
        leadership_required = False
        leadership_words = ['mentor', 'mentoring', 'lead a team', 'grow the team', 'leadership', 'manage', 'management', 'architect']
        if any(re.search(r'\b' + re.escape(w) + r'\b', jd_lower) for w in leadership_words):
            leadership_required = True
            
        # 5. Extract Education requirements
        education_reqs = []
        for edu_name, aliases in KNOWN_EDUCATION.items():
            if any(re.search(r'\b' + re.escape(alias) + r'\b', jd_lower) for alias in aliases):
                education_reqs.append(edu_name)
                
        # 6. Extract Location preferences
        locations = []
        for loc in KNOWN_LOCATIONS:
            if re.search(r'\b' + re.escape(loc) + r'\b', jd_lower):
                locations.append(loc.title())
                
        # 7. Soft skills
        soft_skills = []
        for soft_name, aliases in KNOWN_SOFT_SKILLS.items():
            if any(re.search(r'\b' + re.escape(alias) + r'\b', jd_lower) for alias in aliases):
                soft_skills.append(soft_name)
                
        # 8. Domain expertise
        domains = []
        domain_keywords = {
            'fintech': ['fintech', 'finance', 'payment', 'transaction'],
            'hrtech': ['hrtech', 'hr-tech', 'recruiting', 'talent', 'hiring'],
            'saas': ['saas', 'enterprise software', 'b2b'],
            'marketplace': ['marketplace', 'e-commerce', 'ecommerce', 'retail']
        }
        for domain, aliases in domain_keywords.items():
            if any(re.search(r'\b' + re.escape(alias) + r'\b', jd_lower) for alias in aliases):
                domains.append(domain)

        return {
            "min_experience": min_exp,
            "max_experience": max_exp,
            "must_have_skills": list(must_have_skills),
            "nice_to_have_skills": list(nice_to_have_skills),
            "seniority": seniority,
            "leadership_required": leadership_required,
            "education_requirements": education_reqs,
            "locations": locations,
            "soft_skills": soft_skills,
            "domains": domains
        }
