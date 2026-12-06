from collections.abc import Iterable

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import NumericType

SUBMISSION_COLUMNS = ["id", "target"]


def validate_submission(
    submission: pd.DataFrame,
    expected_ids: Iterable[object],
) -> None:
    if not isinstance(submission, pd.DataFrame):
        raise TypeError("Submission must be a pandas DataFrame")
    if submission.columns.tolist() != SUBMISSION_COLUMNS:
        raise ValueError(
            f"Submission columns must be exactly {SUBMISSION_COLUMNS}")

    ids = submission["id"]
    expected_ids = pd.Index(list(expected_ids))
    if ids.isna().any() or expected_ids.hasnans:
        raise ValueError("Submission and expected IDs must not contain nulls")
    if ids.duplicated().any():
        raise ValueError("Submission IDs must be unique")
    if expected_ids.has_duplicates:
        raise ValueError("Expected IDs must be unique")
    if len(ids) != len(expected_ids) or not np.array_equal(
        ids.to_numpy(), expected_ids.to_numpy()
    ):
        raise ValueError("Submission IDs must match expected IDs in order")

    scores = submission["target"]
    if (
        not pd.api.types.is_numeric_dtype(scores.dtype)
        or pd.api.types.is_bool_dtype(scores.dtype)
    ):
        raise ValueError("Submission scores must be numeric")
    score_values = scores.to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.isfinite(score_values).all():
        raise ValueError("Submission scores must be finite")
    if ((score_values < 0) | (score_values > 1)).any():
        raise ValueError("Submission scores must be between 0 and 1")


def validate_spark_submission(
    submission: DataFrame,
    expected_ids: DataFrame,
) -> None:
    if not isinstance(submission, DataFrame):
        raise TypeError("Submission must be a Spark DataFrame")
    if not isinstance(expected_ids, DataFrame):
        raise TypeError("Expected IDs must be a Spark DataFrame")
    if submission.columns != SUBMISSION_COLUMNS:
        raise ValueError(
            f"Submission columns must be exactly {SUBMISSION_COLUMNS}")
    if "id" not in expected_ids.columns:
        raise ValueError("Expected IDs DataFrame must contain an 'id' column")
    if (
        submission.schema["id"].dataType
        != expected_ids.schema["id"].dataType
    ):
        raise ValueError("Submission and expected ID types must match")
    if not isinstance(submission.schema["target"].dataType, NumericType):
        raise TypeError("Submission scores must be numeric")

    ids = submission.select("id")
    expected = expected_ids.select("id")
    if ids.filter(F.col("id").isNull()).limit(1).count():
        raise ValueError("Submission IDs must not contain nulls")
    if expected.filter(F.col("id").isNull()).limit(1).count():
        raise ValueError("Expected IDs must not contain nulls")
    if ids.groupBy("id").count().filter(F.col("count") > 1).limit(1).count():
        raise ValueError("Submission IDs must be unique")
    if (
        expected.groupBy("id")
        .count()
        .filter(F.col("count") > 1)
        .limit(1)
        .count()
    ):
        raise ValueError("Expected IDs must be unique")

    score = F.col("target").cast("double")
    invalid_scores = (
        F.col("target").isNull()
        | F.isnan(score)
        | (score < 0)
        | (score > 1)
    )
    if submission.filter(invalid_scores).limit(1).count():
        raise ValueError("Submission scores must be finite and between 0 and 1")

    if (
        ids.exceptAll(expected).limit(1).count()
        or expected.exceptAll(ids).limit(1).count()
    ):
        raise ValueError("Submission IDs must match expected IDs")
