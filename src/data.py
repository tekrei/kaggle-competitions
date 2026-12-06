from pathlib import Path

import numpy as np
import pandas as pd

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


def change_datatype(df):
    for column in df.columns:
        mx = df[column].max()
        mn = df[column].min()
        if pd.api.types.is_float_dtype(df[column].dtype):
            if mn > np.finfo(np.float16).min and mx < np.finfo(np.float16).max:
                df[column] = df[column].astype(np.float16)
            elif mn > np.finfo(np.float32).min and mx < np.finfo(np.float32).max:
                df[column] = df[column].astype(np.float32)
            else:
                df[column] = df[column].astype(np.float64)
        if pd.api.types.is_integer_dtype(df[column].dtype):
            if mn > np.iinfo(np.int8).min and mx < np.iinfo(np.int8).max:
                df[column] = df[column].astype(np.int8)
            elif mn > np.iinfo(np.int16).min and mx < np.iinfo(np.int16).max:
                df[column] = df[column].astype(np.int16)
            elif mn > np.iinfo(np.int32).min and mx < np.iinfo(np.int32).max:
                df[column] = df[column].astype(np.int32)
            else:
                df[column] = df[column].astype(np.int64)


def read_data():
    data_dir = get_data_dir()
    train_df = pd.read_csv(data_dir / "train.csv", na_values="-1")
    change_datatype(train_df)
    test_df = pd.read_csv(data_dir / "test.csv", na_values="-1")
    change_datatype(test_df)
    return train_df, test_df
