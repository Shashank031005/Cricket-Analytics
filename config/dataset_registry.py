from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from config.expected_schemas import EXPECTED_COLUMNS
from config.settings import get_settings

_DATASETS_DIR = get_settings().datasets_dir


@dataclass(frozen=True)
class RowFilter:
    column: str
    keep: tuple
    label: str


@dataclass(frozen=True)
class FileSpec:
    key: str
    filename: str
    granularity: str
    description: str
    expected_columns: tuple
    required_columns: tuple
    id_columns: tuple = ()
    date_column: Optional[str] = None
    dtypes: dict = field(default_factory=dict)
    row_filter: Optional[RowFilter] = None
    encoding: str = "utf-8"
    notes: str = ""

    @property
    def optional_columns(self):
        required = set(self.required_columns)
        return tuple(c for c in self.expected_columns if c not in required)


@dataclass(frozen=True)
class DatasetSpec:
    dataset_id: str
    name: str
    folder: Path
    file_format: str
    category: str
    cricket_format: str
    competition: str
    gender_scope: str
    granularity: str
    has_ball_by_ball: bool
    date_coverage: str
    date_coverage_source: str
    files: tuple
    relationships: tuple
    analytical_uses: tuple
    auxiliary_resources: tuple = ()
    notes: str = ""

    def file(self, key):
        for spec in self.files:
            if spec.key == key:
                return spec
        raise KeyError(f"{self.dataset_id}: unknown file key '{key}'")

    def path_of(self, key):
        return self.folder / self.file(key).filename


def _f(dataset_id, key, filename, granularity, description, required, **kw):
    expected = EXPECTED_COLUMNS[f"{dataset_id}.{key}"]
    req = expected if required == "ALL" else tuple(required)
    return FileSpec(key, filename, granularity, description, expected, req, **kw)


IPL_ONLY = RowFilter("league", ("IPL",), "men's IPL only (drops WPL)")
IPL_ONLY_PLAYERS = RowFilter("leagues", ("IPL",), "men's IPL only (drops WPL)")
T20WC_MEN = RowFilter("competition", ("Men's T20 World Cup",), "men's T20 World Cup only")
T20WC_MEN_PLAYERS = RowFilter("competitions", ("Men's T20 World Cup",), "men's T20 World Cup only")

TEST = DatasetSpec(
    dataset_id="test",
    name="Test Cricket",
    folder=_DATASETS_DIR / "test",
    file_format="csv",
    category="historical_match_tables",
    cricket_format="Test",
    competition="Test matches",
    gender_scope="men (players_info has 1 female record to review)",
    granularity="match, innings, batter-innings, bowler-innings, partnership, wicket",
    has_ball_by_ball=False,
    date_coverage="1877-03-15 to 2024-03-30",
    date_coverage_source="Phase 0 audit of Match Start Date",
    files=(
        _f("test", "matches", "test_Matches_Data.csv", "match", "One row per Test match",
           ("Match ID", "Match Name", "Match Start Date", "Match End Date", "Team1 Name", "Team2 Name",
            "Match Venue (Stadium)", "Toss Winner", "Toss Winner Choice", "Match Winner"),
           id_columns=("Match ID",), date_column="Match Start Date"),
        _f("test", "batting_card", "test_Batting_Card.csv", "batter-innings", "Batting card per innings",
           ("Match ID", "innings", "team", "batsman", "runs", "balls", "isOut", "wicketType"),
           id_columns=("Match ID", "batsman")),
        _f("test", "bowling_card", "test_Bowling_Card.csv", "bowler-innings", "Bowling card per innings",
           ("Match ID", "innings", "team", "opposition", "bowler id", "balls", "conceded", "wickets"),
           id_columns=("Match ID", "bowler id")),
        _f("test", "fow_card", "test_Fow_Card.csv", "wicket", "Fall of wickets",
           ("Match ID", "innings", "team", "player", "wicket", "runs"), id_columns=("Match ID",)),
        _f("test", "partnership_card", "test_Partnership_Card.csv", "partnership", "Partnerships per wicket",
           ("Match ID", "innings", "for wicket", "team", "player1", "player2",
            "partnership runs", "partnership balls"), id_columns=("Match ID",)),
        _f("test", "players", "players_info.csv", "player", "Player biographical data",
           ("player_id", "player_name", "gender"), id_columns=("player_id",),
           notes="Batting/bowling cards join on player_id, not player_object_id."),
    ),
    relationships=(
        "matches.Match ID = batting_card/bowling_card/fow_card/partnership_card.Match ID",
        "batting_card.batsman, bowling_card.bowler id, fow_card.player, partnership_card.player1/2 = players.player_id",
    ),
    analytical_uses=("match and innings EDA", "batter/bowler/partnership analysis", "match outcome classification",
                     "innings and partnership regression", "player clustering", "GA lineup optimisation",
                     "itemset mining on innings and partnership profiles"),
    notes="Not ball-by-ball. No chase analysis. Fields are missing by era.",
)

IPL = DatasetSpec(
    dataset_id="ipl",
    name="Men's IPL",
    folder=_DATASETS_DIR / "ipl",
    file_format="csv",
    category="franchise_t20_league",
    cricket_format="T20",
    competition="Indian Premier League (men)",
    gender_scope="men; files also contain WPL rows, removed by row_filter",
    granularity="delivery, match, player-season, team-season, team-phase-season, venue",
    has_ball_by_ball=True,
    date_coverage="2008-04-18 to 2026-05-31 (men's IPL)",
    date_coverage_source="Phase 1 metadata, date column of filtered view",
    files=(
        _f("ipl", "deliveries", "deliveries.csv", "delivery", "One row per delivery",
           ("match_id", "league", "season", "date", "innings", "is_super_over", "batting_team", "bowling_team",
            "over_number", "batter", "bowler", "runs_batter", "runs_extras", "runs_total", "is_legal_ball",
            "is_wicket"),
           id_columns=("match_id", "batter_id", "bowler_id"), date_column="date", row_filter=IPL_ONLY,
           dtypes={"substitution": "str", "batting_team_won": "boolean"},
           notes="batting_team_won is an outcome label: never a feature."),
        _f("ipl", "matches", "matches.csv", "match", "One row per match",
           ("match_id", "league", "season", "date", "team1", "team2", "toss_winner", "toss_decision",
            "winner", "result", "venue"),
           id_columns=("match_id",), date_column="date", row_filter=IPL_ONLY),
        _f("ipl", "players", "players.csv", "player", "Player registry",
           ("player", "cricsheet_id", "leagues"), id_columns=("cricsheet_id",), row_filter=IPL_ONLY_PLAYERS),
        _f("ipl", "team_names", "team_names.csv", "team", "Team name history",
           ("team_name_as_recorded", "league", "current_name"), row_filter=IPL_ONLY),
        _f("ipl", "batting", "batting.csv", "player-season", "Batting totals per player-season",
           ("league", "season", "batter_id", "batter", "team", "runs", "balls_faced"),
           id_columns=("batter_id",), row_filter=IPL_ONLY),
        _f("ipl", "bowling", "bowling.csv", "player-season", "Bowling totals per player-season",
           ("league", "season", "bowler_id", "bowler", "team", "balls", "runs_conceded", "wickets"),
           id_columns=("bowler_id",), row_filter=IPL_ONLY),
        _f("ipl", "teams_season", "teams_season.csv", "team-season", "Team totals per season",
           ("league", "season", "team", "matches", "wins"), row_filter=IPL_ONLY),
        _f("ipl", "team_phase_season", "team_phase_season.csv", "team-phase-season",
           "Team batting per phase per season",
           ("league", "season", "batting_team", "phase", "team_runs"), row_filter=IPL_ONLY),
        _f("ipl", "venues", "venues.csv", "venue", "Venue names as recorded",
           ("league", "venue_as_recorded", "ground", "ground_city"), row_filter=IPL_ONLY),
        _f("ipl", "data_dictionary", "data_dictionary.csv", "reference", "Source data dictionary", "ALL"),
        _f("ipl", "changelog", "changelog.csv", "reference", "Source snapshot log", "ALL"),
    ),
    relationships=(
        "matches.match_id = deliveries.match_id",
        "deliveries.batter_id/bowler_id = players.cricsheet_id = batting.batter_id/bowling.bowler_id",
        "team names -> team_names.current_name",
        "matches.venue -> venues.venue_as_recorded -> venues master (Phase 2)",
    ),
    analytical_uses=("full EDA", "phase analysis", "chase success", "itemset mining", "classification",
                     "regression", "clustering", "GA lineup optimisation", "LCS chase states"),
    notes="WPL rows exist in every table; filter on league, never on team name.",
)

ODI = DatasetSpec(
    dataset_id="odi",
    name="ODI Cricket",
    folder=_DATASETS_DIR / "odi",
    file_format="csv",
    category="international_ball_by_ball",
    cricket_format="ODI",
    competition="All men's ODIs in file (includes World Cup matches)",
    gender_scope="men (not verifiable from columns)",
    granularity="delivery",
    has_ball_by_ball=True,
    date_coverage="2002-12-29 to 2023-06-09",
    date_coverage_source="Phase 0 audit of start_date",
    files=(
        _f("odi", "deliveries", "ODI_ball_by_ball_updated.csv", "delivery", "One row per delivery",
           ("match_id", "season", "start_date", "venue", "innings", "ball", "batting_team", "bowling_team",
            "striker", "non_striker", "bowler", "runs_off_bat", "extras", "wicket_type", "player_dismissed"),
           id_columns=("match_id",), date_column="start_date",
           notes="No winner, target or toss columns. No player ids."),
    ),
    relationships=("match_id only; ODI World Cup matches overlap by date + team pair (Phase 2)",),
    analytical_uses=("EDA", "innings and phase analysis", "derived chase labels", "itemset mining",
                     "classification", "regression", "clustering", "Spark benchmark"),
)

ODI_WC = DatasetSpec(
    dataset_id="odi_wc",
    name="ODI World Cup",
    folder=_DATASETS_DIR / "odi_wc",
    file_format="csv",
    category="international_tournament",
    cricket_format="ODI",
    competition="ICC Men's Cricket World Cup",
    gender_scope="men",
    granularity="match, delivery",
    has_ball_by_ball=True,
    date_coverage="2003-02-09 to 2023-11-19",
    date_coverage_source="Phase 0 audit of Match_Dataset date",
    files=(
        _f("odi_wc", "matches", "Match_Dataset.csv", "match", "One row per match (241)",
           ("match_id", "date", "venue", "city", "team1", "team2", "toss_winner", "toss_decision", "winner"),
           id_columns=("match_id",), date_column="date",
           notes="toss_winner and winner are 0/1 indexes (0 = team1). Unnamed: 0 is a saved index."),
        _f("odi_wc", "deliveries", "Ball_by_Ball Dataset.csv", "delivery", "One row per delivery",
           ("match_id", "inning", "batting_team", "bowling_team", "over", "ball_in_over", "batter", "bowler",
            "runs_off_bat", "extras", "total_runs", "is_wicket", "current_score", "wickets_lost",
            "balls_bowled", "run_rate", "winner"),
           id_columns=("match_id",),
           notes="Precomputed fields unverified; balls_bowled counts extras; winner is outcome."),
    ),
    relationships=("Match_Dataset.match_id = Ball_by_Ball Dataset.match_id",),
    analytical_uses=("EDA", "chase success", "LCS chase states", "classification", "clustering"),
    auxiliary_resources=(
        "Data Files/Data Files/*.json: 265 Cricsheet matches, used only to validate the CSV (decision D1b). "
        "Not loaded in Phase 1.",
    ),
    notes="CSV holds 241 matches; the JSON folder lists 265.",
)

T20I = DatasetSpec(
    dataset_id="t20i",
    name="Men's T20I",
    folder=_DATASETS_DIR / "t20i",
    file_format="csv",
    category="international_ball_by_ball",
    cricket_format="T20",
    competition="All men's T20Is in file (includes T20 World Cup matches)",
    gender_scope="men (not verifiable from columns)",
    granularity="delivery",
    has_ball_by_ball=True,
    date_coverage="2005-02-17 to 2023-08-22",
    date_coverage_source="Phase 0 audit of Date",
    files=(
        _f("t20i", "deliveries", "ball_by_ball_it20.csv", "delivery", "One row per delivery",
           ("Match ID", "Date", "Venue", "Bat First", "Bat Second", "Innings", "Over", "Ball", "Batter",
            "Bowler", "Batter Runs", "Extra Runs", "Runs From Ball", "Wicket", "Innings Runs",
            "Innings Wickets", "Winner", "Chased Successfully", "Valid Ball"),
           id_columns=("Match ID",), date_column="Date",
           notes="Target Score is filled on innings-1 rows (future information)."),
    ),
    relationships=("Match ID only; T20 World Cup matches identified by date + team pair (Phase 2)",),
    analytical_uses=("EDA", "chase success", "LCS chase states", "classification", "regression",
                     "clustering", "Spark benchmark"),
)

T20_WC = DatasetSpec(
    dataset_id="t20_wc",
    name="Men's T20 World Cup",
    folder=_DATASETS_DIR / "t20_wc",
    file_format="csv",
    category="international_tournament",
    cricket_format="T20",
    competition="ICC Men's T20 World Cup",
    gender_scope="men; files also contain women's rows, removed by row_filter",
    granularity="delivery, match, player-edition, team-edition, venue",
    has_ball_by_ball=True,
    date_coverage="2007-09-11 to 2026-03-08 (men's editions)",
    date_coverage_source="editions.csv men's rows",
    files=(
        _f("t20_wc", "deliveries", "deliveries.csv", "delivery", "One row per delivery",
           ("match_id", "competition", "edition", "date", "innings", "is_super_over", "batting_team",
            "bowling_team", "over_number", "batter", "bowler", "runs_total", "is_legal_ball", "is_wicket"),
           id_columns=("match_id", "batter_id", "bowler_id"), date_column="date", row_filter=T20WC_MEN,
           dtypes={"substitution": "str", "batting_team_won": "boolean"},
           notes="batting_team_won is an outcome label: never a feature."),
        _f("t20_wc", "matches", "matches.csv", "match", "One row per match",
           ("match_id", "competition", "edition", "date", "team1", "team2", "toss_winner", "toss_decision",
            "winner", "result", "venue"),
           id_columns=("match_id",), date_column="date", row_filter=T20WC_MEN),
        _f("t20_wc", "batting", "batting.csv", "player-edition", "Batting totals per edition",
           ("competition", "edition", "batter_id", "batter", "team", "runs", "balls_faced"),
           id_columns=("batter_id",), row_filter=T20WC_MEN),
        _f("t20_wc", "bowling", "bowling.csv", "player-edition", "Bowling totals per edition",
           ("competition", "edition", "bowler_id", "bowler", "team", "balls", "runs_conceded", "wickets"),
           id_columns=("bowler_id",), row_filter=T20WC_MEN),
        _f("t20_wc", "teams_season", "teams_season.csv", "team-edition", "Team totals per edition",
           ("competition", "edition", "team", "matches", "wins"), row_filter=T20WC_MEN),
        _f("t20_wc", "editions", "editions.csv", "edition", "Tournament editions",
           ("competition", "edition", "matches_count", "first_match", "last_match"),
           date_column="first_match", row_filter=T20WC_MEN),
        _f("t20_wc", "venues", "venues.csv", "venue", "Venue names as recorded",
           ("competition", "venue_as_recorded", "ground", "ground_city"), row_filter=T20WC_MEN),
        _f("t20_wc", "players", "players.csv", "player", "Player registry",
           ("player", "cricsheet_id", "competitions"), id_columns=("cricsheet_id",),
           row_filter=T20WC_MEN_PLAYERS),
        _f("t20_wc", "data_dictionary", "data_dictionary.csv", "reference", "Source data dictionary", "ALL"),
        _f("t20_wc", "changelog", "changelog.csv", "reference", "Source snapshot log", "ALL"),
    ),
    relationships=(
        "matches.match_id = deliveries.match_id",
        "deliveries.batter_id/bowler_id = players.cricsheet_id",
        "matches.venue -> venues.venue_as_recorded -> venues master (Phase 2)",
    ),
    analytical_uses=("full EDA", "chase success", "itemset mining", "classification", "clustering",
                     "LCS chase states"),
    notes="Women's rows exist in every table; filter on competition.",
)

VENUES = DatasetSpec(
    dataset_id="venues",
    name="Venue Master",
    folder=_DATASETS_DIR / "venues",
    file_format="csv",
    category="reference",
    cricket_format="all",
    competition="all",
    gender_scope="not applicable",
    granularity="venue",
    has_ball_by_ball=False,
    date_coverage="not applicable",
    date_coverage_source="not applicable",
    files=(
        _f("venues", "master", "venues_master.csv", "venue", "Venue attributes",
           ("venue_id", "canonical_name", "city", "country"), id_columns=("venue_id",),
           notes=("Decision D4: use only validated attributes. 201 of 245 rows carry country "
                  "'International' and the placeholder coordinate (20.0, 75.0); boundary and pitch "
                  "columns are unvalidated until Phase 2.")),
    ),
    relationships=("venue names from every dataset map to venue_id by entity resolution (Phase 2)",),
    analytical_uses=("venue analysis on validated attributes only",),
)

REGISTRY = {d.dataset_id: d for d in (TEST, IPL, ODI, ODI_WC, T20I, T20_WC, VENUES)}


def get_dataset(dataset_id):
    if dataset_id not in REGISTRY:
        raise KeyError(f"Unknown dataset '{dataset_id}'. Registered: {sorted(REGISTRY)}")
    return REGISTRY[dataset_id]


def iter_file_specs():
    for dataset in REGISTRY.values():
        for spec in dataset.files:
            yield dataset, spec
