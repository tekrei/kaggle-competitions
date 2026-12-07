from pathlib import Path

import numpy as np
import pandas as pd

PSSDP_COMPETITION = "porto-seguro-safe-driver-prediction"
SANTANDER_COMPETITION = "santander-customer-satisfaction"
SANTANDER_TRANSACTION_COMPETITION = (
    "santander-customer-transaction-prediction"
)
HOME_CREDIT_COMPETITION = "home-credit-default-risk"
IEEE_FRAUD_COMPETITION = "ieee-fraud-detection"
FAVORITA_COMPETITION = "favorita-grocery-sales-forecasting"
IEEE_TRANSACTION_CATEGORICAL_COLUMNS = frozenset({
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
    *(f"M{index}" for index in range(1, 10)),
})
IEEE_IDENTITY_CATEGORICAL_COLUMNS = frozenset({
    "id_12",
    "id_15",
    "id_16",
    "id_23",
    "id_27",
    "id_28",
    "id_29",
    "id_30",
    "id_31",
    "id_33",
    "id_34",
    "id_35",
    "id_36",
    "id_37",
    "id_38",
    "DeviceType",
    "DeviceInfo",
})
SUPPORTED_COMPETITIONS = (
    PSSDP_COMPETITION,
    SANTANDER_COMPETITION,
    SANTANDER_TRANSACTION_COMPETITION,
    HOME_CREDIT_COMPETITION,
    IEEE_FRAUD_COMPETITION,
    FAVORITA_COMPETITION,
)
REGRESSION_COMPETITIONS = (FAVORITA_COMPETITION,)
INPUT_DIR = Path(__file__).resolve().parent.parent / "input"


def competition_column_names(competition):
    if competition == PSSDP_COMPETITION:
        return "id", "target"
    if competition == SANTANDER_COMPETITION:
        return "ID", "TARGET"
    if competition == SANTANDER_TRANSACTION_COMPETITION:
        return "ID_code", "target"
    if competition == HOME_CREDIT_COMPETITION:
        return "SK_ID_CURR", "TARGET"
    if competition == IEEE_FRAUD_COMPETITION:
        return "TransactionID", "isFraud"
    if competition == FAVORITA_COMPETITION:
        return "id", "unit_sales"
    raise ValueError(f"Unsupported competition: {competition}")


def competition_files(competition):
    competition_column_names(competition)
    if competition == HOME_CREDIT_COMPETITION:
        return "application_train.csv", "application_test.csv"
    if competition == IEEE_FRAUD_COMPETITION:
        return "train_transaction.csv", "test_transaction.csv"
    return "train.csv", "test.csv"


def competition_auxiliary_files(competition):
    competition_column_names(competition)
    if competition == IEEE_FRAUD_COMPETITION:
        return "train_identity.csv", "test_identity.csv"
    return ()


def _extract_favorita_archives(data_dir, missing_files):
    import py7zr

    for filename in missing_files:
        archive_path = data_dir / f"{filename}.7z"
        if not archive_path.is_file():
            continue
        with py7zr.SevenZipFile(archive_path, mode="r") as archive:
            archive.extract(path=data_dir, targets=[filename])


def get_data_dir(competition=PSSDP_COMPETITION):
    required_files = (
        *competition_files(competition),
        *competition_auxiliary_files(competition),
    )
    local_dir = (
        INPUT_DIR
        if competition == PSSDP_COMPETITION
        else INPUT_DIR / competition
    )
    if all((local_dir / filename).is_file() for filename in required_files):
        return local_dir

    import kagglehub

    data_dir = Path(kagglehub.competition_download(competition))
    missing_files = [filename for filename in required_files
                     if not (data_dir / filename).is_file()]
    if competition == FAVORITA_COMPETITION:
        _extract_favorita_archives(data_dir, missing_files)
        missing_files = [filename for filename in required_files
                         if not (data_dir / filename).is_file()]
    if missing_files:
        raise FileNotFoundError(
            "KaggleHub download is missing required competition files: "
            + ", ".join(missing_files))
    return data_dir


def change_datatype(df, allow_float16=True):
    for column in df.columns:
        if not pd.api.types.is_numeric_dtype(df[column].dtype):
            continue
        mx = df[column].max()
        mn = df[column].min()
        if pd.api.types.is_float_dtype(df[column].dtype):
            if (
                allow_float16
                and mn > np.finfo(np.float16).min
                and mx < np.finfo(np.float16).max
            ):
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


def _read_ieee_csv(path, identity=False):
    categorical_columns = (
        IEEE_IDENTITY_CATEGORICAL_COLUMNS
        if identity
        else IEEE_TRANSACTION_CATEGORICAL_COLUMNS
    )
    columns = pd.read_csv(path, nrows=0).columns
    dtypes = {}
    for column in columns:
        normalized_column = column.replace("-", "_")
        if column == "TransactionID":
            dtypes[column] = np.int32
        elif column == "isFraud":
            dtypes[column] = np.int8
        elif normalized_column in categorical_columns:
            dtypes[column] = "category"
        else:
            dtypes[column] = np.float32
    return pd.read_csv(path, dtype=dtypes)


def _merge_ieee_identity(transaction_df, identity_path):
    identity_df = _read_ieee_csv(identity_path, identity=True)
    identity_df = identity_df.rename(
        columns=lambda column: column.replace("-", "_"))
    if (
        not transaction_df["TransactionID"].is_unique
        or not identity_df["TransactionID"].is_unique
    ):
        raise ValueError("IEEE-CIS TransactionID values must be unique")

    identity_features = (
        identity_df.set_index("TransactionID")
        .reindex(transaction_df["TransactionID"].to_numpy())
    )
    identity_features.index = transaction_df.index
    return pd.concat([transaction_df, identity_features], axis=1)


def read_data(competition=PSSDP_COMPETITION):
    id_column, target_column = competition_column_names(competition)
    train_filename, test_filename = competition_files(competition)
    data_dir = get_data_dir(competition)
    read_csv_options = (
        {}
        if competition in (
            SANTANDER_TRANSACTION_COMPETITION,
            HOME_CREDIT_COMPETITION,
            IEEE_FRAUD_COMPETITION,
        )
        else {"na_values": "-1"}
    )
    allow_float16 = competition not in (
        SANTANDER_TRANSACTION_COMPETITION,
        HOME_CREDIT_COMPETITION,
        IEEE_FRAUD_COMPETITION,
    )
    if competition == IEEE_FRAUD_COMPETITION:
        print("Reading IEEE-CIS training transactions...", flush=True)
        train_df = _read_ieee_csv(data_dir / train_filename)
        print(
            f"Loaded training transactions {train_df.shape}; "
            "reading identity data...",
            flush=True,
        )
    elif competition == FAVORITA_COMPETITION:
        favorita_dtypes = {
            "id": np.uint32,
            "store_nbr": np.uint8,
            "item_nbr": np.uint32,
            "unit_sales": np.float32,
            "onpromotion": "boolean",
        }
        train_df = pd.read_csv(
            data_dir / train_filename,
            dtype=favorita_dtypes,
            parse_dates=["date"],
        )
        test_df = pd.read_csv(
            data_dir / test_filename,
            dtype=favorita_dtypes,
            parse_dates=["date"],
        )
        for column in ("store_nbr", "item_nbr"):
            categories = pd.Index(train_df[column].unique()).union(
                pd.Index(test_df[column].unique())
            )
            category_dtype = pd.CategoricalDtype(categories=categories)
            train_df[column] = train_df[column].astype(category_dtype)
            test_df[column] = test_df[column].astype(category_dtype)
    else:
        train_df = pd.read_csv(
            data_dir / train_filename, **read_csv_options)
        change_datatype(train_df, allow_float16=allow_float16)
    if competition == IEEE_FRAUD_COMPETITION:
        train_identity, test_identity = competition_auxiliary_files(
            competition)
        train_df = _merge_ieee_identity(
            train_df, data_dir / train_identity)
        print(
            f"Loaded training data with identity features {train_df.shape}.",
            flush=True,
        )

    if competition == IEEE_FRAUD_COMPETITION:
        print("Reading IEEE-CIS test transactions...", flush=True)
        test_df = _read_ieee_csv(data_dir / test_filename)
        print(
            f"Loaded test transactions {test_df.shape}; "
            "reading identity data...",
            flush=True,
        )
    elif competition != FAVORITA_COMPETITION:
        test_df = pd.read_csv(
            data_dir / test_filename, **read_csv_options)
        change_datatype(test_df, allow_float16=allow_float16)
    if competition == IEEE_FRAUD_COMPETITION:
        test_df = _merge_ieee_identity(
            test_df, data_dir / test_identity)
        print(
            f"Loaded test data with identity features {test_df.shape}.",
            flush=True,
        )

    rename_columns = {
        column: normalized
        for column, normalized in (
            (id_column, "id"),
            (target_column, "target"),
        )
        if column != normalized
    }
    train_df = train_df.rename(columns=rename_columns)
    test_df = test_df.rename(columns=rename_columns)
    return train_df, test_df
