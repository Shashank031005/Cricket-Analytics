# Data quality report

109 automated checks: 87 pass, 22 warn, 0 fail.

## Warnings (documented, not hidden)

| dataset | check | failing | total | note |
|---|---|---|---|---|
| ipl | legal balls above format limit (120) | 1 | 2480 | source anomaly (limit+1); innings quarantined |
| ipl | matches with fewer than 2 innings | 6 | 1243 | abandoned or truncated data |
| ipl | possible duplicate legal deliveries | 102 | 295732 | same ball signature |
| t20_wc | legal balls above format limit (120) | 1 | 665 | source anomaly (limit+1); innings quarantined |
| t20_wc | matches with fewer than 2 innings | 3 | 334 | abandoned or truncated data |
| t20_wc | possible duplicate legal deliveries | 33 | 76446 | same ball signature |
| odi | innings with >10 wickets | 1 | 4559 | source anomaly; innings quarantined |
| odi | legal balls above format limit (300) | 15 | 4559 | source anomaly (limit+1); innings quarantined |
| odi | matches with fewer than 2 innings | 61 | 2310 | abandoned or truncated data |
| odi | possible duplicate legal deliveries | 161 | 1229346 | same ball signature |
| t20i | innings with >10 wickets | 1 | 3684 | source anomaly; innings quarantined |
| t20i | legal balls above format limit (120) | 8 | 3684 | source anomaly (limit+1); innings quarantined |
| t20i | possible duplicate legal deliveries | 121 | 425119 | same ball signature |
| odi | women's matches detected and excluded (>=5 women-only names) | 365 | 2675 | heuristic from WPL/women's T20 WC player lists; raw file unchanged |
| ipl | target != innings-1 total + 1 | 23 | 1237 | D/L or revised targets |
| odi_wc | target from ball table != innings-1 total + 1 (see odi_wc note Q2) | 100 | 241 | audited in Phase 0; revised targets suspected |
| t20_wc | target != innings-1 total + 1 | 17 | 318 | D/L or revised targets |
| t20i | target != innings-1 total + 1 | 68 | 1842 | D/L or revised targets |
| t20i | innings-1 rows carrying Target Score (future info) | 1842 | 1842 | excluded from features |
| test | batsman ids not in players_info.player_id | 155 | 101574 | unmapped ids keep raw id |
| test | balls faced missing (era dependent) | 33231 | 101574 | missing share by decade: {1870: 0.72, 1880: 0.806, 1890: 0.988, 1900: 0.968, 1910: 0.649, 1920: 0.719, 1930: 0.729, 1940: 0.737, 1950: 0.938, 1960: 0.745, 1970: 0.395, 1980: 0.215, 1990: 0.114, 2000: 0.113, 2010: 0.102, 2020: 0.107} |
| test | female records in players_info | 1 | 6701 | review before player analysis |

## Cleaned match counts

{'ipl': 1243, 'odi': 2310, 'odi_wc': 241, 't20_wc': 334, 't20i': 1842, 'test': 2537}

## Overlaps

{'odi_wc in odi': {'children': 241, 'found': 202}, 't20_wc in t20i': {'children': 334, 'found': 221}}

## Venue attribute validation (venue master, 245 venues)

{'geo_validated': 44, 'boundary_validated': 33, 'pitch_validated': 44}

Full report: `outputs/reports/data_quality_report.json`. Mapping tables: `data/mappings/`.