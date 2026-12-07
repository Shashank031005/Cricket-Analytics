from pyspark.sql import functions as F
from pyspark.sql.window import Window


def validate_schema(df, required):
    missing = [c for c in required if c not in df.columns]
    return {"missing": missing, "rows": df.count(), "columns": len(df.columns)}


def null_report(df):
    exprs = [F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]
    return df.agg(*exprs).collect()[0].asDict()


def clean_deliveries(df, women_match_ids):
    d = df.withColumn("over", F.floor(F.col("ball") + F.lit(1e-6)).cast("int") + 1)
    d = d.withColumn("legal", F.col("wides").isNull() & F.col("noballs").isNull())
    d = d.withColumn("runs_total", F.col("runs_off_bat") + F.col("extras"))
    d = d.withColumn("is_wicket", F.col("wicket_type").isNotNull())
    d = d.filter(~F.col("match_id").isin(women_match_ids)) if women_match_ids else d
    w = Window.partitionBy("match_id", "innings").rowsBetween(Window.unboundedPreceding, Window.currentRow)
    return d.withColumn("legal_balls_cum", F.sum(F.col("legal").cast("int")).over(w))
