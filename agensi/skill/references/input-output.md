# Input and output contract

The UTF-8 JSON request must be an object with a `job` object and
a `candidates` array (1–500 records, maximum 5 MiB total).

## Job criteria (must be explicitly confirmed)

- `required_skills`: nonempty array of skill strings or objects with
  `name` and an optional `min_months` number. Maximum 80.
- `preferred_skills`: optional array using the same format. No duplicates
  after case/alias normalization, and no overlap with required skills.
- `min_years_experience`: optional number indicating a job-related minimum,
  not a maximum. If it is not explicitly required, omit it.

## Pseudonymous candidate evidence

- `candidate_id`: unique pseudonymous token (letters, digits, underscores
  or hyphens, up to 64 characters). Never use a real name or contact detail.
- `skills`: array of up to 200 strings or objects with `name`, optional
  `duration_months`, and optional self-reported `proficiency`.
  Omit or set null when not supplied, and use an empty array only when
  the source explicitly has no documented skills. Do not fabricate duration.
- `profile.years_of_experience`: optional number or null; only include
  job-relevant experience that is actually reported. This is a separate status,
  not part of the required-skill evidence percentage.
- `career_history`: optional array of objects with `start_date`, `end_date`
  (YYYY-MM-DD), and reported `duration_months`. Do not include company or title.
  Leave ongoing end dates null. Only completed dates are compared with durations.
- `education`: optional array of objects containing only `start_year` and
  `end_year` for chronological consistency checks. No institution, prestige,
  qualification or graduation year inference should be used to judge capability.

Numbers must be numeric JSON values, not numeric strings. Unknown values may
be null. Skills are case-insensitively normalized; known aliases (e.g. sklearn
to scikit-learn) are mapped to one term. Unknown technical skills are matched
literally after normalization. Technical skill names must be clean labels,
not entire descriptions. Unused fields are not consumed by the algorithm,
but extract minimized input rather than sending private raw source records.

## Output

Per-candidate entries preserve the input order. The coverage figure is
100 times the number of directly documented required criteria divided by the
number of required criteria. A required skill with a minimum duration only
counts if its reported duration meets that minimum. When conflicting durations
exist, request clarification rather than assuming either value is correct.
A missing skills array produces null coverage (not zero).

Status values:

- `documented`: directly named and duration requirement (if any) is met,
  according to the supplied evidence; it still requires human verification.
- `not_documented`: no exact skill entry; not proof of absence.
- `unknown`: entire skill evidence array missing.
- `duration_unknown` / `duration_conflict`: cannot establish the stated minimum.
- `reported_duration_below_minimum`: supplied duration is below the criterion;
  verify before drawing any conclusion.

Related skills from the original knowledge graph are displayed separately,
not counted as an exact match. Preferred skills and experience are separate.
`verification_notes` flags only apparent data inconsistencies, not misconduct.
The script never emits a hire/reject recommendation or orders people by score.

Optional model mode adds `skill_text_cosine_similarity` in [-1, 1] using
only the canonical technical skill-label lists. This similarity measures text
proximity and is not confidence, a probability, or evidence of competence.
It does not affect coverage or order. Null means no available skill text.
