# Provenance and adaptation

Original source: TalentMind AI Team, MIT, 2026
https://github.com/Shifa3016/talentmind-ai
Base commit: 283a5fb55f7bc9c3c0f35c5e89e69a888e8833e1

This skill embeds the original technical skill category graph from
src/matching/engine.py and technical aliases from src/agents/job_agent.py,
with additional common software-skill aliases. Related skills are now
explanatory prompts, not automatic substitutes. The optional local
Sentence Transformer and cosine similarity follow the core idea in the
original engine, but operate only on canonical job-related skill labels.

The original honeypot helper's date, duration and zero-month expert-skill
checks were adapted to flag potential inconsistencies for human review
rather than remove people. The fixed hackathon dataset date was removed;
ongoing and incomplete careers are not treated as contradictions solely
due to missing information.

Deliberate differences from the hackathon implementation:
- No fixed seniority, current-title blacklist, company-based exclusion,
  employer/college prestige, notice period, platform activity, location,
  career-stability or cultural-fit scoring.
- No original composite employment ranking, hire/reject labels, inherited
  fairness claims or unverified performance guarantees.
- Explicit, confirmed technical job criteria instead of heuristic job
  description classification; no minimum duration unless the job warrants it.
- No demographic profiling; documented evidence only, unknowns explicit.
- No original candidate dataset, cached embeddings, candidate cache, UI,
  submission outputs or model weights, and no writes back to the original app.

The original source files and main branch are unchanged. This is a distinct
adaptation, not a drop-in reproduction of the original challenge benchmark.
Retain the MIT copyright and license notice in distributions.
