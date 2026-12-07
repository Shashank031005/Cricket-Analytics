import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.prediction import prediction_pipeline as PP
from src.prediction import match_prediction as MP


def main():
    print("models trained:", PP.build_registry())
    print(MP.predict("first_innings_total", "ipl_over10", "ridge", {"runs": 85, "wickets": 2})["prediction"])
    print(MP.predict("test_draw", "test", "logistic_regression", {"year": 2015, "team1_inn1": 350, "team2_inn1": 320, "toss_bat": 1})["probability"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
