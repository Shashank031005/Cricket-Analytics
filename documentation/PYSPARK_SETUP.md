# PySpark setup and project pipeline

The main project pipeline includes a Spark-native data mining step. PySpark is pinned to `3.5.3` in `requirements.txt`; use Java 17 for the supported local configuration.

## Windows setup

1. Install a JDK 17 distribution and set `JAVA_HOME`.
2. Open a new terminal and verify `java -version`.
3. Create and activate the project virtual environment.
4. Install dependencies: `pip install -r requirements.txt`.
5. If required by your Windows Hadoop setup, configure `HADOOP_HOME` / `winutils.exe` for the local Spark runtime.
6. Smoke test Spark:

```powershell
python -c "from pyspark.sql import SparkSession; s=SparkSession.builder.master('local[1]').getOrCreate(); print(s.version); s.range(5).show(); s.stop()"
```

## Spark pipeline stage

Run the whole workflow with `python scripts/run_pipeline.py`. The PySpark stage is `scripts/run_spark_mining.py`, which is reached after transaction and chase-state artifacts are generated.

- Frequent itemsets and association rules: Spark MLlib `FPGrowth` operates on transaction sets supplied as Spark DataFrames.
- Chase classification: Spark ML pipelines fit Logistic Regression, Decision Tree, Random Forest, and Naive Bayes models. The train/test split is computed using a hash of match UID, so deliveries from a match are not split across training and test sets.
- Results are written by the user's execution to `outputs/statistics/spark/`. The code package does not contain fabricated or precomputed result values.

The existing custom algorithm scripts remain individually executable for course-method comparisons. `scripts/run_fim.py` is an optional Python benchmarking runner and is not the default main-pipeline FIM engine.

## Pipeline API

- `POST /api/pipeline/run` starts the pipeline. Optional query parameters: `extended=true`, `python_fim=true`.
- `GET /api/pipeline/status` reports whether the process is running and the return code after completion.
- Server startup does not automatically begin expensive analysis.

## Troubleshooting

- `Unsupported class file major version`: align Java version with Spark; use JDK 17 for this pinned stack.
- `Could not locate executable winutils.exe`: configure Hadoop compatibility utilities if your Windows Spark runtime requires them.
- `Python worker failed to connect back`: ensure the Spark worker uses the active project Python environment.
- Out of memory: reduce `spark.sql.shuffle.partitions` and driver-memory settings in the Spark session builder; avoid raising driver memory beyond the available machine RAM.
