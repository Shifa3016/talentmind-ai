"""Regression tests using synthetic pseudonymous profiles only."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "skill/scripts/review.py"
EXAMPLE = ROOT / "skill/examples/request.json"
spec = importlib.util.spec_from_file_location("review", SCRIPT)
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def example():
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def single(candidate, job=None):
    return {"job": job or {"required_skills": ["python"]}, "candidates": [candidate]}


class TestReview(unittest.TestCase):
    def test_example_and_determinism(self):
        expected = json.loads((ROOT / "skill/examples/response.json").read_text())
        self.assertEqual(review.compare(example()), expected)
        self.assertEqual(review.compare(example()), review.compare(example()))

    def test_direct_evidence_and_experience(self):
        result = review.compare(example())["candidate_evidence"][0]
        self.assertEqual(result["required_skill_evidence_coverage_pct"], 100)
        self.assertEqual(result["experience"]["status"], "reported_minimum_met")
        self.assertFalse(result["verification_notes"])

    def test_transfer_is_not_direct_evidence(self):
        result = review.compare(example())["candidate_evidence"][1]
        self.assertEqual(result["required_skill_evidence_coverage_pct"], 33.33)
        self.assertEqual(result["required_skill_evidence"][0]["related_reported_skills"], ["elasticsearch"])
        self.assertEqual(result["required_skill_evidence"][2]["related_reported_skills"], ["tensorflow"])
        self.assertEqual(result["required_skill_evidence"][0]["status"], "not_documented")

    def test_missing_duration(self):
        r = review.compare(example())["candidate_evidence"][2]
        self.assertEqual(r["required_skill_evidence"][0]["status"], "duration_unknown")
        self.assertTrue(r["check_missing_or_conflicting_evidence"])
        self.assertEqual(r["experience"]["status"], "unknown")

    def test_missing_skill_list_is_unknown(self):
        r = review.compare(example())["candidate_evidence"][3]
        self.assertIsNone(r["required_skill_evidence_coverage_pct"])
        self.assertTrue(all(s["status"] == "unknown" for s in r["required_skill_evidence"]))

    def test_explicit_empty_skill_list(self):
        c = {"candidate_id": "x", "skills": []}
        r = review.compare(single(c))["candidate_evidence"][0]
        self.assertEqual(r["required_skill_evidence_coverage_pct"], 0)
        self.assertEqual(r["required_skill_evidence"][0]["status"], "not_documented")

    def test_general_technical_role(self):
        r = review.compare(single({"candidate_id": "x", "skills": ["JS", "React.js"]},
                                  {"required_skills": ["JavaScript", "React"]}))
        self.assertEqual(r["candidate_evidence"][0]["required_skill_evidence_coverage_pct"], 100)

    def test_data_quality_is_review_note_not_exclusion(self):
        r = review.compare(example())
        self.assertEqual(r["comparison_count"], 4)
        self.assertTrue(r["candidate_evidence"][2]["verification_notes"])
        self.assertEqual([x["candidate_id"] for x in r["candidate_evidence"]],
                         ["example_A", "example_B", "example_C", "example_D"])

    def test_no_false_flag_for_open_history(self):
        c = {"candidate_id": "x", "skills": ["python"],
             "career_history": [{"start_date": "2019-01-01", "end_date": None,
                                 "duration_months": 12}]}
        r = review.compare(single(c))["candidate_evidence"][0]
        self.assertFalse(r["verification_notes"])

    def test_zero_month_expert_clarification(self):
        c = {"candidate_id": "x", "skills": [
            {"name": s, "duration_months": 0, "proficiency": "expert"}
            for s in ["python", "sql", "git"]
        ]}
        r = review.compare(single(c))["candidate_evidence"][0]
        self.assertIn("zero reported months", r["verification_notes"][0])

    def test_conflicting_duration(self):
        c = {"candidate_id": "x", "skills": [
            {"name": "Python", "duration_months": 1},
            {"name": "python3", "duration_months": 36}]}
        r = review.compare(single(c, {"required_skills": [
            {"name": "python", "min_months": 12}]}))["candidate_evidence"][0]
        self.assertEqual(r["required_skill_evidence"][0]["status"], "duration_conflict")
        self.assertEqual(r["required_documented_count"], 0)

    def test_duplicate_candidate_rejected(self):
        p = example()
        p["candidates"].append(copy.deepcopy(p["candidates"][0]))
        with self.assertRaises(review.InputError):
            review.compare(p)

    def test_duplicate_criteria_rejected(self):
        with self.assertRaises(review.InputError):
            review.compare(single({"candidate_id": "x", "skills": ["python"]},
                                  {"required_skills": ["python", "python3"]}))

    def test_invalid_numbers_rejected(self):
        for invalid in ("12", -1, True, float("nan"), float("inf"), 10**300):
            with self.subTest(value=invalid):
                with self.assertRaises(review.InputError):
                    review.compare(single({"candidate_id": "x", "skills": [
                        {"name": "python", "duration_months": invalid}]}))

    def test_required_criteria_missing(self):
        with self.assertRaises(review.InputError):
            review.compare({"job": {}, "candidates": [{"candidate_id": "x", "skills": []}]})

    def test_private_and_unrelated_fields_do_not_affect_output(self):
        p = example()
        baseline = review.compare(p)
        c = p["candidates"][0]
        c.update({"name": "synthetic-private-name", "redrob_signals": {"github_activity_score": 99},
                  "gender": "synthetic-private-field"})
        c["profile"].update({"location": "unrelated city", "summary": "private bio"})
        c["career_history"][0].update({"company": "unrelated company"})
        self.assertEqual(review.compare(p), baseline)

    def test_optional_similarity_hook(self):
        p = example()
        seen = []
        def fake_similarity(job, skills):
            seen.extend([job, *skills])
            return [0.8, 0.3, -0.5]
        semantic = review.compare(p, fake_similarity)
        baseline = review.compare(p)
        for i, r in enumerate(semantic["candidate_evidence"]):
            self.assertEqual(r.pop("skill_text_cosine_similarity"), [0.8, 0.3, -0.5, None][i])
            self.assertEqual(r, baseline["candidate_evidence"][i])
        self.assertNotIn("example_A", " ".join(seen))
        self.assertIn("python", seen[0])

    def test_nonfinite_optional_similarity_rejected(self):
        with self.assertRaises(RuntimeError):
            review.compare(example(), lambda *_: [float("nan"), 0, 0])

    def test_missing_model_error(self):
        with tempfile.TemporaryDirectory() as d:
            proc = subprocess.run([sys.executable, str(SCRIPT), "--input", str(EXAMPLE),
                                   "--model-dir", str(Path(d) / "missing")],
                                  text=True, capture_output=True)
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(proc.stdout, "")
        self.assertIn("already installed", proc.stderr)

    def test_cli_reads_stdin_independently(self):
        with tempfile.TemporaryDirectory() as d:
            isolated = Path(d) / "temporary_review.py"
            isolated.write_bytes(SCRIPT.read_bytes())
            proc = subprocess.run([sys.executable, str(isolated)], cwd=d,
                                  input=EXAMPLE.read_text(), text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout), review.compare(example()))

    def test_duplicate_json_keys_error(self):
        proc = subprocess.run([sys.executable, str(SCRIPT)], input='{"job":{},"job":{}}',
                              text=True, capture_output=True)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("duplicate JSON", proc.stderr)
        self.assertEqual(proc.stdout, "")

    def test_zip_reproducibility_and_smoke_test(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            files = [d / "one.zip", d / "two.zip"]
            for f in files:
                p = subprocess.run([sys.executable, str(ROOT / "build_zip.py"), "--out", str(f)],
                                   capture_output=True, text=True)
                self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(files[0].read_bytes(), files[1].read_bytes())
            with zipfile.ZipFile(files[0]) as zipf:
                self.assertIsNone(zipf.testzip())
                self.assertIn("SKILL.md", zipf.namelist())
                self.assertEqual(sum(x.endswith("SKILL.md") for x in zipf.namelist()), 1)
                self.assertFalse(any("data_cache" in x or "__pycache__" in x for x in zipf.namelist()))
                zipf.extractall(d / "extracted")
            extracted = d / "extracted"
            p = subprocess.run([sys.executable, str(extracted / "scripts/review.py"),
                                "--input", str(extracted / "examples/request.json")],
                               capture_output=True, text=True, cwd=d)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(json.loads(p.stdout), review.compare(example()))


if __name__ == "__main__":
    unittest.main()
