from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

from config.dataset_registry import get_dataset
from config.settings import get_settings

ODI_SCHEMA = StructType([
    StructField("match_id", IntegerType()), StructField("season", StringType()), StructField("start_date", StringType()),
    StructField("venue", StringType()), StructField("innings", IntegerType()), StructField("ball", DoubleType()),
    StructField("batting_team", StringType()), StructField("bowling_team", StringType()), StructField("striker", StringType()),
    StructField("non_striker", StringType()), StructField("bowler", StringType()), StructField("runs_off_bat", IntegerType()),
    StructField("extras", IntegerType()), StructField("wides", DoubleType()), StructField("noballs", DoubleType()),
    StructField("byes", DoubleType()), StructField("legbyes", DoubleType()), StructField("penalty", DoubleType()),
    StructField("wicket_type", StringType()), StructField("player_dismissed", StringType()),
    StructField("other_wicket_type", StringType()), StructField("other_player_dismissed", StringType())])


def get_spark(app="cricket-analytics", cores="local[*]", shuffle_partitions=16):
    return (SparkSession.builder.appName(app).master(cores).config("spark.sql.shuffle.partitions", shuffle_partitions)
            .config("spark.driver.memory", "2g").getOrCreate())


def read_odi(spark):
    dataset = get_dataset("odi")
    path = dataset.path_of("deliveries")
    return spark.read.csv(path.as_posix(), header=True, schema=ODI_SCHEMA)


def read_women_names(spark):
    path = get_settings().project_root / "data" / "mappings" / "cricsheet_player_universe.csv"
    return spark.read.csv(path.as_posix(), header=True)
