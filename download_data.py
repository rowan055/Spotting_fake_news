"""Download the Kaggle Fake and Real News dataset into News_dataset/.

Usage:
    pip install kagglehub
    python download_data.py

The dataset is the ISOT corpus (23,481 fake and 21,417 real articles). It is kept out of
the repository because the two CSVs are 117 MB together.
"""

import shutil
from pathlib import Path

DATASET = "clmentbisaillon/fake-and-real-news-dataset"
DEST = Path(__file__).parent / "News_dataset"
FILES = ("Fake.csv", "True.csv")


def main() -> None:
    DEST.mkdir(exist_ok=True)
    missing = [f for f in FILES if not (DEST / f).exists()]
    if not missing:
        print(f"Nothing to do, both files are already in {DEST}")
        return

    try:
        import kagglehub
    except ImportError:
        raise SystemExit(
            "kagglehub is not installed. Run: pip install kagglehub\n"
            f"Or download {DATASET} from Kaggle and put Fake.csv and True.csv in {DEST}"
        )

    print(f"Downloading {DATASET} ...")
    src = Path(kagglehub.dataset_download(DATASET))
    for name in missing:
        matches = list(src.rglob(name))
        if not matches:
            raise SystemExit(f"{name} was not found in the downloaded dataset at {src}")
        shutil.copy(matches[0], DEST / name)
        print(f"Copied {name} -> {DEST / name}")


if __name__ == "__main__":
    main()
