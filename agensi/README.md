# Agensi distribution (TalentMind AI)

The original app remains unchanged. This directory is an independent
adaptation suitable for packaging an agent skill.

- skill/: ZIP-ready skill contents, including root SKILL.md.
- tests/: standard-library regression tests.
- build_zip.py: create and validate the exact marketplace ZIP.
- LISTING.md: proposed free listing copy and requirements.

From the repository root run:

    python -m unittest discover -s agensi/tests -v
    python agensi/build_zip.py --out talentmind-ai-agensi-v1.0.0.zip

Upload ONLY the generated ZIP, not GitHub's full repository archive.
Start with a free listing and no Agensi tools. Review the package and
try the skill in an actual agent before listing; marketplace approval and
the optional model runtime are not verified by the core tests.
