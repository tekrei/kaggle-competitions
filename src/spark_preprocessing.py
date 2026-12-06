from pyspark.ml import Pipeline
from pyspark.ml.feature import OneHotEncoder, StringIndexer
from pyspark.sql import DataFrame
from pyspark.sql.types import StringType


def encode_string_categoricals(train_data: DataFrame, test_data: DataFrame):
    columns = [
        field.name for field in train_data.schema.fields
        if field.name not in ("id", "target")
        and isinstance(field.dataType, StringType)
    ]
    if not columns:
        return train_data, test_data

    indexed_columns = [f"{column}__index" for column in columns]
    encoded_columns = [f"{column}__onehot" for column in columns]
    indexers = [
        StringIndexer(
            inputCol=column,
            outputCol=indexed_column,
            handleInvalid="keep",
        )
        for column, indexed_column in zip(columns, indexed_columns)
    ]
    encoder = OneHotEncoder(
        inputCols=indexed_columns,
        outputCols=encoded_columns,
        handleInvalid="keep",
    )
    model = Pipeline(stages=[*indexers, encoder]).fit(train_data)

    train_data = model.transform(train_data)
    test_data = model.transform(test_data)
    return (
        train_data.drop(*columns, *indexed_columns),
        test_data.drop(*columns, *indexed_columns),
    )


def index_string_categoricals(train_data: DataFrame, test_data: DataFrame):
    columns = [
        field.name for field in train_data.schema.fields
        if field.name not in ("id", "target")
        and isinstance(field.dataType, StringType)
    ]
    if not columns:
        return train_data, test_data

    indexed_columns = [f"{column}__index" for column in columns]
    indexers = [
        StringIndexer(
            inputCol=column,
            outputCol=indexed_column,
            handleInvalid="keep",
        )
        for column, indexed_column in zip(columns, indexed_columns)
    ]
    model = Pipeline(stages=indexers).fit(train_data)
    train_data = model.transform(train_data).drop(*columns)
    test_data = model.transform(test_data).drop(*columns)
    for column, indexed_column in zip(columns, indexed_columns):
        train_data = train_data.withColumnRenamed(indexed_column, column)
        test_data = test_data.withColumnRenamed(indexed_column, column)
    return train_data, test_data
