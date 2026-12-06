from pathlib import Path

from pyspark.sql import SparkSession

from data import (
    competition_auxiliary_files,
    competition_column_names,
    competition_files,
)


def _read_csv(spark, path):
    return spark.read.csv(
        str(path),
        header="true",
        inferSchema="true",
    )


def _normalize_identity_columns(data):
    return data.toDF(
        *(column.replace("-", "_") for column in data.columns))


def read_spark_data(
    spark: SparkSession,
    data_dir: Path,
    competition: str,
):
    train_filename, test_filename = competition_files(competition)
    train_data = _read_csv(spark, data_dir / train_filename)
    test_data = _read_csv(spark, data_dir / test_filename)
    id_column, target_column = competition_column_names(competition)

    auxiliary_files = competition_auxiliary_files(competition)
    if auxiliary_files:
        train_identity = _normalize_identity_columns(
            _read_csv(spark, data_dir / auxiliary_files[0]))
        test_identity = _normalize_identity_columns(
            _read_csv(spark, data_dir / auxiliary_files[1]))
        train_data = train_data.join(
            train_identity, on=id_column, how="left")
        test_data = test_data.join(
            test_identity, on=id_column, how="left")

    train_data = (
        train_data
        .withColumnRenamed(id_column, "id")
        .withColumnRenamed(target_column, "target")
    )
    test_data = test_data.withColumnRenamed(id_column, "id")
    return train_data, test_data
