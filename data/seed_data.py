"""Verify sample resumes/JDs and initialize output folders."""

from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent


def main() -> None:
    resumes = list((DATA_DIR / "resumes").glob("*.txt"))
    jds = list((DATA_DIR / "jds").glob("*.txt"))
    prep_dir = DATA_DIR / "prep_sheets"
    prep_dir.mkdir(parents=True, exist_ok=True)
    print(f"Verified {len(resumes)} sample resumes and {len(jds)} sample JDs in {DATA_DIR}")
    print(f"Prep sheets output directory ready at {prep_dir}")


if __name__ == "__main__":
    main()
