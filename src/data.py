from pathlib import Path

COMPETITION = "porto-seguro-safe-driver-prediction"
INPUT_DIR = Path(__file__).resolve().parent.parent / "input"


def get_data_dir():
    required_files = ("train.csv", "test.csv")
    if all((INPUT_DIR / filename).is_file() for filename in required_files):
        return INPUT_DIR

    import kagglehub

    data_dir = Path(kagglehub.competition_download(COMPETITION))
    missing_files = [filename for filename in required_files
                     if not (data_dir / filename).is_file()]
    if missing_files:
        raise FileNotFoundError(
            "KaggleHub download is missing required competition files: "
            + ", ".join(missing_files))
    return data_dir
