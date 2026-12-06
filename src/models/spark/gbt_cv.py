
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import SparkSession
from pyspark.sql.types import *

from cli import parse_script_args
from data import competition_column_names, competition_files, get_data_dir
from spark_preprocessing import encode_string_categoricals
from submission import validate_spark_submission

# A simple Apache Spark MLLib GBTClassifier with CrossValidation example


def main(argv=None):
    args = parse_script_args(
        "Train a Spark Gradient-Boosted Tree model with cross-validation.",
        default_folds=6,
        argv=argv,
    )
    spark = SparkSession.builder.appName("Spark for PSSDP").getOrCreate()

    spark.sparkContext.setCheckpointDir('checkpoint/')

    data_dir = get_data_dir(args.competition)
    train_filename, test_filename = competition_files(args.competition)
    train_data = spark.read.csv(
        str(data_dir / train_filename), header="true", inferSchema="true")
    train_data = train_data.na.fill(-1)
    test_data = spark.read.csv(
        str(data_dir / test_filename), header="true", inferSchema="true")
    test_data = test_data.na.fill(-1)
    id_column, target_column = competition_column_names(args.competition)
    train_data = (train_data
                  .withColumnRenamed(id_column, "id")
                  .withColumnRenamed(target_column, "target"))
    test_data = test_data.withColumnRenamed(id_column, "id")

    print(
        f"loaded training ({train_data.count()}, {len(train_data.columns)}) "
        f"and testing ({test_data.count()}, {len(test_data.columns)})"
    )

    # drop ps_calc_* columns
    ps_calc_columns = [
        column for column in train_data.columns
        if column.startswith("ps_calc_") and column in test_data.columns
    ]
    train_data = train_data.drop(*ps_calc_columns)
    test_data = test_data.drop(*ps_calc_columns)
    train_data, test_data = encode_string_categoricals(
        train_data, test_data)

    print(
        "after preprocessing training "
        f"({train_data.count()}, {len(train_data.columns)}) "
        f"and testing ({test_data.count()}, {len(test_data.columns)})"
    )


    ignore = ['id', 'target']
    assembler = VectorAssembler(
        inputCols=[x for x in train_data.columns if x not in ignore],
        outputCol='features')

    train_data = (assembler.transform(train_data).select("target", "features"))

    # with 500 iterations, GINI is around ~0.275 for submissions
    iteration = 500
    gbt = GBTClassifier(labelCol="target",
                        featuresCol="features", maxIter=iteration,
                        seed=args.seed)

    evaluator = BinaryClassificationEvaluator(labelCol="target")

    # no parameter search
    paramGrid = ParamGridBuilder().build()

    # 6-fold cross validation
    crossval = CrossValidator(
        estimator=gbt,
        estimatorParamMaps=paramGrid,
        evaluator=evaluator,
        numFolds=args.folds,
        seed=args.seed,
    )


    model = crossval.fit(train_data)

    print(f"trained GBT classifier:{model}")

    # display CV score
    auc_roc = model.avgMetrics[0]
    print(f"AUC ROC = {auc_roc:g}")
    gini = (2 * auc_roc - 1)
    print(f"GINI ~={gini:g}")


    # prepare submission
    predictions = model.transform(
        assembler.transform(test_data).select("features"))

    print("predicted testing data")

    # extract ids from test data
    ids = test_data.select("id").rdd.map(lambda x: x[0])

    # we should provide probability of 2nd class
    targets = predictions.select("probability").rdd.map(
        lambda x: float(x[0][1]))

    # create data frame consists of id and probabilities
    submission = spark.createDataFrame(ids.zip(targets), StructType([StructField(
        "id", test_data.schema["id"].dataType, True),
        StructField("target", DoubleType(), True)]))

    # store results after coalescing
    output_path = args.output_dir / f'{iteration}-{auc_roc}-{gini}.csv'
    submission = (submission
                  .withColumnRenamed("id", id_column)
                  .withColumnRenamed("target", target_column))
    expected_ids = test_data.select("id").withColumnRenamed("id", id_column)
    validate_spark_submission(
        submission,
        expected_ids,
        id_column=id_column,
        score_column=target_column,
    )
    submission.coalesce(1).write.csv(str(output_path), header="true")


    print("exported predictions for submission")

    spark.stop()

if __name__ == "__main__":
    main()
