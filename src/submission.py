from collections.abc import Iterable

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import NumericType


def validate_submission(
    submission: pd.DataFrame,
    expected_ids: Iterable[object],
    id_column="id",
    score_column="target",
    score_bounds=(0, 1),
) -> None:
    if not isinstance(submission, pd.DataFrame):
        raise TypeError("Submission must be a pandas DataFrame")
    columns = [id_column, score_column]
    if submission.columns.tolist() != columns:
        raise ValueError(
            f"Submission columns must be exactly {columns}")

    ids = submission[id_column]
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

    scores = submission[score_column]
    if (
        not pd.api.types.is_numeric_dtype(scores.dtype)
        or pd.api.types.is_bool_dtype(scores.dtype)
    ):
        raise ValueError("Submission scores must be numeric")
    score_values = scores.to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.isfinite(score_values).all():
        raise ValueError("Submission scores must be finite")
    lower_bound, upper_bound = score_bounds
    if (
        lower_bound is not None
        and upper_bound is not None
        and ((score_values < lower_bound) | (score_values > upper_bound)).any()
    ):
        raise ValueError(
            f"Submission scores must be between {lower_bound} "
            f"and {upper_bound}")
    if lower_bound is not None and (score_values < lower_bound).any():
        raise ValueError(f"Submission scores must be at least {lower_bound}")
    if upper_bound is not None and (score_values > upper_bound).any():
        raise ValueError(f"Submission scores must be at most {upper_bound}")


def validate_spark_submission(
    submission: DataFrame,
    expected_ids: DataFrame,
    id_column="id",
    score_column="target",
) -> None:
    if not isinstance(submission, DataFrame):
        raise TypeError("Submission must be a Spark DataFrame")
    if not isinstance(expected_ids, DataFrame):
        raise TypeError("Expected IDs must be a Spark DataFrame")
    columns = [id_column, score_column]
    if submission.columns != columns:
        raise ValueError(
            f"Submission columns must be exactly {columns}")
    if id_column not in expected_ids.columns:
        raise ValueError(
            f"Expected IDs DataFrame must contain an '{id_column}' column")
    if (
        submission.schema[id_column].dataType
        != expected_ids.schema[id_column].dataType
    ):
        raise ValueError("Submission and expected ID types must match")
    if not isinstance(submission.schema[score_column].dataType, NumericType):
        raise TypeError("Submission scores must be numeric")

    ids = submission.select(id_column)
    expected = expected_ids.select(id_column)
    if ids.filter(F.col(id_column).isNull()).limit(1).count():
        raise ValueError("Submission IDs must not contain nulls")
    if expected.filter(F.col(id_column).isNull()).limit(1).count():
        raise ValueError("Expected IDs must not contain nulls")
    if (
        ids.groupBy(id_column)
        .count()
        .filter(F.col("count") > 1)
        .limit(1)
        .count()
    ):
        raise ValueError("Submission IDs must be unique")
    if (
        expected.groupBy(id_column)
        .count()
        .filter(F.col("count") > 1)
        .limit(1)
        .count()
    ):
        raise ValueError("Expected IDs must be unique")

    score = F.col(score_column).cast("double")
    invalid_scores = (
        F.col(score_column).isNull()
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
