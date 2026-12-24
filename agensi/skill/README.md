# TalentMind AI — Agent Skill (v1.0.0)

An adaptation of the TalentMind AI Team's explainable technical matching
prototype for a local, human-led evidence review workflow. It runs as a
single standalone Python script and does not need the original dataset,
Streamlit dashboard, model weights, cloud tools, or API accounts.

## Try it locally

From an extracted skill ZIP (Python 3.9 or newer):

    python scripts/review.py --input examples/request.json

The script writes JSON to stdout. Use only synthetic or authorized,
pseudonymous data. The example contains no real candidate information.
Read SKILL.md for the agent workflow and references/input-output.md for
the input contract. See references/model-setup.md for the optional offline
semantic signal and references/provenance.md for the adaptation details.

Do not use this package to make automated employment decisions. There is no
hiring ranking, candidate cutoff, automatic rejection, fraud determination
or guarantee of fairness. The original repository's benchmark claims have
not been independently validated for this release.

Source: https://github.com/Shifa3016/talentmind-ai

Original license and copyright notice are included in LICENSE.
