from pyspark.sql import functions as F
from pyspark.sql.window import Window


def innings_totals(d):
    reg = d.filter(F.col("innings") <= 2)
    return reg.groupBy("match_id", "innings").agg(F.sum("runs_total").alias("runs"), F.sum(F.col("is_wicket").cast("int")).alias("wickets"),
                                                   F.max("legal_balls_cum").alias("legal_balls"), F.first("batting_team").alias("batting_team"))


def phase_features(d):
    phase = (F.when(F.col("over") <= 10, "powerplay").when(F.col("over") <= 40, "middle").otherwise("death"))
    return (d.filter(F.col("innings") <= 2).withColumn("phase", phase).groupBy("match_id", "innings", "phase")
            .agg(F.sum("runs_total").alias("runs"), F.sum(F.col("legal").cast("int")).alias("balls"),
                 F.sum(F.col("is_wicket").cast("int")).alias("wickets")))


def batter_aggregates(d):
    return (d.filter(F.col("legal")).groupBy("striker").agg(F.sum("runs_off_bat").alias("runs"), F.count("*").alias("balls"),
            F.sum((F.col("runs_off_bat") == 4).cast("int")).alias("fours"), F.sum((F.col("runs_off_bat") == 6).cast("int")).alias("sixes"))
            .withColumn("strike_rate", F.col("runs") / F.col("balls") * 100))


def chase_transactions(d, innings):
    first = innings.filter("innings = 1").select("match_id", F.col("runs").alias("inn1_runs"))
    second = d.filter("innings = 2").join(first, "match_id")
    return second.withColumn("runs_scored", F.sum("runs_total").over(
        Window.partitionBy("match_id").orderBy("legal_balls_cum", "ball").rowsBetween(Window.unboundedPreceding, 0)))
