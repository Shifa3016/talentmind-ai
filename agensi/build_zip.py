"""Create a reproducible Agensi distribution from a strict package manifest."""
import argparse
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent / "skill"
MANIFEST = (
    "SKILL.md",
    "LICENSE",
    "README.md",
    "requirements-optional.txt",
    "scripts/review.py",
    "references/input-output.md",
    "references/model-setup.md",
    "references/provenance.md",
    "examples/request.json",
    "examples/response.json",
)


def build(destination):
    if destination.suffix.lower() != ".zip":
        raise ValueError("output must have .zip extension")
    destination = destination.resolve()
    if ROOT == destination or ROOT in destination.parents:
        raise ValueError("output ZIP must be outside the skill directory")
    for name in MANIFEST:
        path = ROOT / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing or unexpected source: {name}")
        path.read_text(encoding="utf-8")
    frontmatter = (ROOT / "SKILL.md").read_text(encoding="utf-8").split("---", 2)
    if len(frontmatter) != 3 or frontmatter[0] or not all(
        any(line.startswith(key + ": ") for line in frontmatter[1].splitlines())
        for key in ("name", "description")
    ):
        raise ValueError("Expected root SKILL.md with name and description")
    if (ROOT / "scripts/review.py").stat().st_size >= 20_000:
        raise ValueError("Review script is above the 20 KB guideline")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=9) as archive:
        for name in sorted(MANIFEST):
            info = zipfile.ZipInfo(name, (2026, 12, 24, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, (ROOT / name).read_bytes())
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None or archive.namelist() != sorted(MANIFEST):
            raise ValueError("Invalid zip")
        if destination.stat().st_size >= 50_000_000:
            raise ValueError("Upload limit exceeded")
    print(f"Validated {len(MANIFEST)} files, {destination.stat().st_size} bytes: {destination}")
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    build(parser.parse_args().out)
