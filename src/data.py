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
SUPPORTED_COMPETITIONS = (
    PSSDP_COMPETITION,
    SANTANDER_COMPETITION,
    SANTANDER_TRANSACTION_COMPETITION,
    HOME_CREDIT_COMPETITION,
    IEEE_FRAUD_COMPETITION,
)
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
    if missing_files:
        raise FileNotFoundError(
            "KaggleHub download is missing required competition files: "
            + ", ".join(missing_files))
    return data_dir


def change_datatype(df, allow_float16=True):
    for column in df.columns:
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


def _merge_ieee_identity(transaction_df, identity_path):
    identity_df = pd.read_csv(identity_path)
    identity_df = identity_df.rename(
        columns=lambda column: column.replace("-", "_"))
    change_datatype(identity_df, allow_float16=False)
    if (
        not transaction_df["TransactionID"].is_unique
        or not identity_df["TransactionID"].is_unique
    ):
        raise ValueError("IEEE-CIS TransactionID values must be unique")

    identity_df = identity_df.set_index("TransactionID")
    identity_features = pd.DataFrame(
        {
            column: transaction_df["TransactionID"].map(identity_df[column])
            for column in identity_df.columns
        },
        index=transaction_df.index,
    )
    change_datatype(identity_features, allow_float16=False)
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
    train_df = pd.read_csv(
        data_dir / train_filename, **read_csv_options)
    allow_float16 = competition not in (
        SANTANDER_TRANSACTION_COMPETITION,
        HOME_CREDIT_COMPETITION,
        IEEE_FRAUD_COMPETITION,
    )
    change_datatype(train_df, allow_float16=allow_float16)
    if competition == IEEE_FRAUD_COMPETITION:
        train_identity, test_identity = competition_auxiliary_files(
            competition)
        train_df = _merge_ieee_identity(
            train_df, data_dir / train_identity)

    test_df = pd.read_csv(
        data_dir / test_filename, **read_csv_options)
    change_datatype(test_df, allow_float16=allow_float16)
    if competition == IEEE_FRAUD_COMPETITION:
        test_df = _merge_ieee_identity(
            test_df, data_dir / test_identity)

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
