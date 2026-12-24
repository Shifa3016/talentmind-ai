"""TalentMind AI: local, auditable job-evidence comparison.

Adapted from the TalentMind AI Team MIT-licensed knowledge graph and
technical matching pipeline (see LICENSE and references/provenance.md).
Only the Python standard library is needed for the default mode.
"""
from __future__ import annotations

import argparse
from datetime import date
import json
import math
from pathlib import Path
import re
import sys
import unicodedata

KNOWLEDGE_GRAPH = {
    'data_science': ['analytics', 'data cleaning', 'lightgbm', 'matplotlib', 'numpy', 'pandas', 'scikit-learn', 'seaborn', 'sql', 'statsmodels', 'xgboost'],
    'deep_learning': ['backpropagation', 'cnns', 'diffusion models', 'gans', 'gradient descent', 'keras', 'neural networks', 'pytorch', 'reinforcement learning', 'rnns', 'tensorflow', 'yolo'],
    'mlops': ['aws', 'azure', 'ci/cd', 'docker', 'dvc', 'gcp', 'git', 'kubeflow', 'kubernetes', 'mlflow', 'mlops', 'sagemaker', 'terraform', 'triton', 'weights & biases'],
    'nlp': ['bert', 'claude', 'embeddings', 'gpt', 'image classification', 'langchain', 'llms', 'nlp', 'nltk', 'rag', 'sbert', 'sentence-transformers', 'spacy', 'speech recognition', 'text generation', 'transformers', 'tts'],
    'retrieval': ['ann search', 'bm25', 'collaborative filtering', 'dense retrieval', 'elasticsearch', 'faiss', 'hybrid retrieval', 'hybrid search', 'indexing', 'information retrieval', 'milvus', 'opensearch', 'qdrant', 'recommendation systems', 'vector search'],
}

SKILL_ALIASES = {
    'analytics': ['analytics'],
    'ann search': ['ann search', 'ann retrieval'],
    'aws': ['aws'],
    'azure': ['azure'],
    'backpropagation': ['backpropagation'],
    'bert': ['bert'],
    'bm25': ['bm25'],
    'c#': ['c#', 'c sharp'],
    'c++': ['c++', 'cpp'],
    'ci/cd': ['ci/cd', 'cicd'],
    'claude': ['claude'],
    'cnns': ['cnn', 'cnns'],
    'collaborative filtering': ['collaborative filtering'],
    'data cleaning': ['data cleaning'],
    'deep learning': ['deep learning'],
    'dense retrieval': ['dense retrieval'],
    'diffusion models': ['diffusion models', 'diffusion model'],
    'docker': ['docker'],
    'dvc': ['dvc'],
    'elasticsearch': ['elasticsearch', 'elastic search'],
    'embeddings': ['embeddings', 'embedding'],
    'faiss': ['faiss'],
    'fastapi': ['fastapi', 'fast api'],
    'gans': ['gan', 'gans'],
    'gcp': ['gcp'],
    'git': ['git'],
    'gpt': ['gpt', 'gpt-4', 'chatgpt'],
    'gradient descent': ['gradient descent'],
    'hybrid retrieval': ['hybrid retrieval'],
    'hybrid search': ['hybrid search'],
    'image classification': ['image classification'],
    'indexing': ['indexing'],
    'information retrieval': ['information retrieval'],
    'javascript': ['javascript', 'js'],
    'keras': ['keras'],
    'kubeflow': ['kubeflow'],
    'kubernetes': ['kubernetes', 'k8s'],
    'langchain': ['langchain'],
    'lightgbm': ['lightgbm'],
    'llms': ['llm', 'llms', 'large language models'],
    'machine learning': ['machine learning', 'ml'],
    'matplotlib': ['matplotlib'],
    'milvus': ['milvus'],
    'mlflow': ['mlflow'],
    'mlops': ['mlops'],
    'neural networks': ['neural network', 'neural networks'],
    'nlp': ['nlp', 'natural language processing'],
    'nltk': ['nltk'],
    'node.js': ['node.js', 'nodejs'],
    'numpy': ['numpy'],
    'opensearch': ['opensearch', 'open search'],
    'pandas': ['pandas'],
    'postgresql': ['postgresql', 'postgres'],
    'python': ['python', 'python3'],
    'pytorch': ['pytorch'],
    'qdrant': ['qdrant'],
    'rag': ['rag', 'retrieval-augmented generation', 'retrieval augmented generation'],
    'react': ['react', 'react.js', 'reactjs'],
    'recommendation systems': ['recommendation systems', 'recsys'],
    'reinforcement learning': ['reinforcement learning'],
    'rest api': ['rest api', 'restful api'],
    'rnns': ['rnn', 'rnns'],
    'sagemaker': ['sagemaker'],
    'sbert': ['sbert'],
    'scikit-learn': ['scikit-learn', 'sklearn'],
    'seaborn': ['seaborn'],
    'sentence-transformers': ['sentence-transformers', 'sentence transformers'],
    'spacy': ['spacy'],
    'speech recognition': ['speech recognition'],
    'sql': ['sql'],
    'statsmodels': ['statsmodels'],
    'tensorflow': ['tensorflow'],
    'terraform': ['terraform'],
    'text generation': ['text generation'],
    'transformers': ['transformers', 'transformer'],
    'triton': ['triton', 'triton inference server'],
    'tts': ['tts', 'text-to-speech'],
    'typescript': ['typescript', 'ts'],
    'vector databases': ['vector database', 'vector databases', 'vector db'],
    'vector search': ['vector search', 'vector search engine'],
    'weights & biases': ['weights & biases', 'wandb'],
    'xgboost': ['xgboost'],
    'yolo': ['yolo'],
}

MAX_INPUT_BYTES = 5 * 1024 * 1024
MAX_CANDIDATES = 500
MAX_SKILLS = 200
MAX_REQUIREMENTS = 80
VERSION = "1.0.0"

class InputError(ValueError):
    """Invalid or ambiguous structured input."""


def clean_text(value, label, max_len=120):
    if not isinstance(value, str) or not value.strip() or len(value) > max_len:
        raise InputError(f"{label} must be a nonempty string of at most {max_len} characters")
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise InputError(f"{label} must not contain control characters")
    return value.strip()


def normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


_ALIAS_INDEX = {normalize(a): k for k, aliases in SKILL_ALIASES.items()
                for a in [k, *aliases]}


def canonical_skill(value, label="skill name"):
    value = normalize(clean_text(value, label))
    return _ALIAS_INDEX.get(value, value)


def object_value(value, label):
    if not isinstance(value, dict):
        raise InputError(f"{label} must be an object")
    return value


def list_value(value, label, maximum):
    if not isinstance(value, list) or len(value) > maximum:
        raise InputError(f"{label} must be an array of at most {maximum} items")
    return value


def nonnegative(value, label, maximum):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InputError(f"{label} must be a JSON number or null")
    if not 0 <= value <= maximum or not math.isfinite(value):
        raise InputError(f"{label} must be between 0 and {maximum}")
    return float(value)


def parse_iso(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def parse_requirements(raw, label):
    result = {}
    for index, item in enumerate(list_value(raw, label, MAX_REQUIREMENTS)):
        loc = f"{label}[{index}]"
        item = {"name": item} if isinstance(item, str) else object_value(item, loc)
        name = canonical_skill(item.get("name"), loc + ".name")
        minimum = nonnegative(item.get("min_months"), loc + ".min_months", 1200)
        if name in result:
            raise InputError(f"{label} has a duplicate canonical skill")
        result[name] = minimum
    return result


def parse_job(raw):
    job = object_value(raw, "job")
    required = parse_requirements(job.get("required_skills"), "job.required_skills")
    if not required:
        raise InputError("job.required_skills cannot be empty; confirm the job criteria first")
    preferred = parse_requirements(job.get("preferred_skills", []), "job.preferred_skills")
    if required.keys() & preferred.keys():
        raise InputError("a skill cannot be both required and preferred")
    minimum = nonnegative(job.get("min_years_experience"), "job.min_years_experience", 100)
    return required, preferred, minimum


def parse_candidate(raw, index):
    c = object_value(raw, f"candidates[{index}]")
    cid = clean_text(c.get("candidate_id"), f"candidates[{index}].candidate_id", 64)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", cid):
        raise InputError("candidate_id must be a pseudonymous identifier using letters, digits, _ or -")
    raw_skills = c.get("skills")
    skills = None if raw_skills is None else {}
    zero_expert = set()
    duration_conflicts = set()
    if raw_skills is not None:
        for index2, item in enumerate(list_value(raw_skills, "candidate.skills", MAX_SKILLS)):
            loc = f"candidate.skills[{index2}]"
            item = {"name": item} if isinstance(item, str) else object_value(item, loc)
            name = canonical_skill(item.get("name"), loc + ".name")
            duration = nonnegative(item.get("duration_months"), loc + ".duration_months", 1200)
            # Do not add separate reports of the same skill together; keep the longer
            # reported duration but flag conflicting known values for clarification.
            previous = skills.get(name)
            if previous is not None and duration is not None and previous != duration:
                duration_conflicts.add(name)
            if name not in skills or (duration is not None and (previous is None or duration > previous)):
                skills[name] = duration
            proficiency = item.get("proficiency")
            if isinstance(proficiency, str) and normalize(proficiency) == "expert" and duration == 0:
                zero_expert.add(name)
    profile = object_value({} if c.get("profile") is None else c["profile"], "candidate.profile")
    exp = nonnegative(profile.get("years_of_experience"), "profile.years_of_experience", 100)
    notes = []
    if duration_conflicts:
        notes.append("Conflicting durations for the same reported skill; clarify the underlying evidence.")
    if len(zero_expert) >= 3:
        notes.append("Three or more skills are marked expert with zero reported months; clarify these entries.")

    # Adapted contradiction checks: review notes, not proof of fraud.
    # Check completed jobs only. Never substitute a fixed dataset reference date.
    for field, left, right in [
        ("career_history", "start_date", "end_date"),
        ("education", "start_year", "end_year"),
    ]:
        rows = c.get(field)
        if rows is None:
            continue
        for i, row in enumerate(list_value(rows, "candidate." + field, 200)):
            row = object_value(row, field + " entry")
            if field == "career_history":
                start, end = parse_iso(row.get(left)), parse_iso(row.get(right))
                if (row.get(left) is not None and start is None) or (row.get(right) is not None and end is None):
                    notes.append(f"Career entry {i+1}: date could not be verified as YYYY-MM-DD.")
                duration = nonnegative(row.get("duration_months"), "career.duration_months", 1200)
                if start and end:
                    if end < start:
                        notes.append(f"Career entry {i+1}: end date is before start date.")
                    elif duration is not None:
                        months = (end.year - start.year) * 12 + end.month - start.month
                        if abs(months - duration) > 3:
                            notes.append(f"Career entry {i+1}: reported duration differs from dates by over three months.")
            else:
                start = nonnegative(row.get(left), "education.start_year", 3000)
                end = nonnegative(row.get(right), "education.end_year", 3000)
                if start is not None and end is not None and end < start:
                    notes.append(f"Education entry {i+1}: end year is before start year.")
    return cid, skills, exp, notes, duration_conflicts


def related_skills(name, skills):
    """Original KG category-neighbor approach; never equate related skills."""
    matches = set()
    for group in KNOWLEDGE_GRAPH.values():
        if name in group:
            matches.update(set(group) & set(skills))
    matches.discard(name)
    return sorted(matches)


def describe_requirements(requirements, skills, conflicts):
    result = []
    for name, minimum in sorted(requirements.items()):
        duration = None if skills is None else skills.get(name)
        related = []
        if skills is None:
            status = "unknown"
        elif name not in skills:
            status = "not_documented"
            related = related_skills(name, skills)
        elif name in conflicts:
            status = "duration_conflict" if minimum else "documented"
        elif not minimum:
            status = "documented"
        elif duration is None:
            status = "duration_unknown"
        elif duration >= minimum:
            status = "documented"
        else:
            status = "reported_duration_below_minimum"
        result.append({
            "skill": name,
            "min_months": minimum,
            "reported_months": duration,
            "status": status,
            "related_reported_skills": related,
        })
    return result


def evaluate_candidate(raw, index, required, preferred, min_exp):
    cid, skills, exp, notes, conflicts = parse_candidate(raw, index)
    req = describe_requirements(required, skills, conflicts)
    pref = describe_requirements(preferred, skills, conflicts)
    documented = sum(r["status"] == "documented" for r in req)
    # Coverage is documented evidence, not inferred competence or probability of success.
    coverage = None if skills is None else round(100 * documented / len(req), 2)
    uncertainty = any(r["status"] in {"unknown", "duration_unknown", "duration_conflict"} for r in req)
    if min_exp is None:
        exp_status = "not_required"
    elif exp is None:
        exp_status = "unknown"
    elif exp >= min_exp:
        exp_status = "reported_minimum_met"
    else:
        exp_status = "reported_below_minimum"
    needs_review = uncertainty or bool(notes) or exp_status == "unknown"
    return {
        "candidate_id": cid,
        "required_skill_evidence_coverage_pct": coverage,
        "required_documented_count": documented,
        "required_count": len(req),
        "required_skill_evidence": req,
        "preferred_skill_evidence": pref,
        "experience": {"minimum_years": min_exp, "reported_years": exp if min_exp is not None else None,
                       "status": exp_status},
        "verification_notes": notes,
        "check_missing_or_conflicting_evidence": needs_review,
    }, sorted(skills) if skills is not None else None


def compare(payload, similarity_fn=None):
    payload = object_value(payload, "input")
    required, preferred, min_exp = parse_job(payload.get("job"))
    candidates = list_value(payload.get("candidates"), "candidates", MAX_CANDIDATES)
    if not candidates:
        raise InputError("candidates must contain at least one record")
    seen = set()
    results, skill_lists = [], []
    for index, record in enumerate(candidates):
        row, skills = evaluate_candidate(record, index, required, preferred, min_exp)
        if row["candidate_id"] in seen:
            raise InputError("candidate_id values must be unique")
        seen.add(row["candidate_id"])
        results.append(row)
        skill_lists.append(skills)
    if similarity_fn is not None:
        # Use only canonical technical skill labels; no candidate identity,
        # biography, career details, employers, location or platform activity.
        nonempty = [i for i, skills in enumerate(skill_lists) if skills]
        for row in results:
            row["skill_text_cosine_similarity"] = None
        if nonempty:
            texts = [", ".join(skill_lists[i]) for i in nonempty]
            sims = list(similarity_fn(", ".join(sorted(required)), texts))
            if len(sims) != len(nonempty):
                raise RuntimeError("Semantic model returned an unexpected number of similarities")
            for i, sim in zip(nonempty, sims):
                sim = float(sim)
                if not math.isfinite(sim):
                    raise RuntimeError("Semantic model returned a nonfinite similarity")
                results[i]["skill_text_cosine_similarity"] = round(max(-1.0, min(1.0, sim)), 4)
    # Preserve input order.
    return {
        "version": VERSION,
        "purpose": "Job-criterion evidence review, not an employment decision.",
        "mode": "direct_evidence_with_optional_local_semantic_similarity" if similarity_fn else "direct_evidence",
        "comparison_count": len(results),
        "method": "Coverage is documented required skills divided by confirmed required skills. Related skills and semantic similarity are separate prompts for verification; neither counts as direct evidence. Missing evidence does not prove a skill is absent.",
        "candidate_evidence": results,
    }


def local_semantic_similarity(model_dir, required, candidate_texts):
    """Optional local all-MiniLM-L6-v2, no automatic downloads or remote code."""
    model_dir = Path(model_dir).expanduser().resolve()
    if not model_dir.is_dir() or not (model_dir / "modules.json").is_file():
        raise InputError("--model-dir must point to an already installed SentenceTransformer model directory")
    if not (model_dir / "model.safetensors").is_file():
        raise InputError("A locally installed safetensors model is required; no pickle weights accepted")
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise InputError("Optional sentence-transformers is not installed; use the default mode or set up the model manually") from exc
    model = SentenceTransformer(str(model_dir), device="cpu", local_files_only=True,
                                trust_remote_code=False, model_kwargs={"use_safetensors": True})
    embeddings = model.encode([required, *candidate_texts], normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False)
    return embeddings[1:] @ embeddings[0]


def read_input(path):
    if path:
        with Path(path).open("rb") as f:
            raw = f.read(MAX_INPUT_BYTES + 1)
    else:
        raw = sys.stdin.buffer.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES:
        raise InputError("input exceeds the 5 MiB limit")
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise InputError("duplicate JSON object key; remove duplicates")
            result[key] = value
        return result
    def invalid_constant(value):
        raise InputError("NaN and Infinity are not permitted in JSON input")
    return json.loads(raw, object_pairs_hook=unique_pairs, parse_constant=invalid_constant)


def main():
    parser = argparse.ArgumentParser(description="TalentMind AI job-evidence review (JSON in, JSON out)")
    parser.add_argument("--input", help="User-approved path to a minimized JSON input; default is stdin")
    parser.add_argument("--model-dir", help="Optional trusted local all-MiniLM-L6-v2 safetensors directory")
    args = parser.parse_args()
    try:
        payload = read_input(args.input)
        similarity_fn = None
        if args.model_dir:
            # Keep optional setup entirely out of default mode.
            similarity_fn = lambda required, texts: local_semantic_similarity(args.model_dir, required, texts)
        result = compare(payload, similarity_fn)
        print(json.dumps(result, ensure_ascii=True, allow_nan=False, indent=2))
        return 0
    except (InputError, OSError, UnicodeError, json.JSONDecodeError) as exc:
        # Never dump input records to the terminal during validation.
        message = str(exc) if isinstance(exc, InputError) else "Could not read valid UTF-8 JSON input"
        print("TalentMind input error: " + message, file=sys.stderr)
        return 2
    except Exception:
        print("TalentMind execution error: verify local dependencies and model or use default mode.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
