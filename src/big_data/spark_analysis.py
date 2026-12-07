import json
from time import perf_counter

import pandas as pd

from config.settings import get_settings
from src.big_data import spark_cleaning as SC
from src.big_data import spark_features as SF
from src.big_data import spark_ingestion as SI

S = get_settings()


def timed(fn):
    t = perf_counter()
    out = fn()
    return out, round(perf_counter() - t, 3)


def pandas_phase_runs():
    d = pd.read_pickle(S.processed_dir / "deliveries_odi.pkl.gz")
    d = d[d.innings <= 2]
    return d.groupby(["innings", pd.cut(d.over, [0, 10, 40, 60], labels=["powerplay", "middle", "death"])], observed=True).runs_total.sum()


def run(women_ids):
    spark = SI.get_spark()
    spark.sparkContext.setLogLevel("WARN")
    raw = SI.read_odi(spark)
    result = {"spark_version": spark.version, "environment": {"master": spark.sparkContext.master, "cores": spark.sparkContext.defaultParallelism}}
    result["schema_validation"] = SC.validate_schema(raw, ["match_id", "innings", "ball", "runs_off_bat", "extras"])
    clean, t_clean = timed(lambda: SC.clean_deliveries(raw, women_ids).cache())
    result["rows_after_cleaning"], result["clean_seconds"] = clean.count(), t_clean
    totals = SF.innings_totals(clean)
    phases = SF.phase_features(clean)
    result["plans"] = {"phase_features": phases._jdf.queryExecution().simpleString()[:1500]}
    spark_out, t_spark = timed(lambda: phases.groupBy("innings", "phase").sum("runs").toPandas())
    pandas_out, t_pandas = timed(pandas_phase_runs)
    result["phase_runs_spark"] = spark_out.to_dict("records")
    result["benchmark"] = {"task": "ODI phase run totals", "spark_seconds": t_spark, "pandas_seconds": t_pandas,
                           "note": "pandas figure excludes CSV parsing (reads a prepared pickle); Spark figure includes lazy CSV scan. Not a like-for-like speed claim."}
    result["innings_count"] = totals.count()
    out = S.outputs_dir / "statistics" / "spark"
    out.mkdir(parents=True, exist_ok=True)
    (out / "spark_run.json").write_text(json.dumps(result, default=str), encoding="utf-8")
    spark.stop()
    return result
