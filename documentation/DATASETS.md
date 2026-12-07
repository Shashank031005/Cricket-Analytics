# Datasets

## Test Cricket (`datasets/test/`)

Test matches. Granularity: match, innings, batter-innings, bowler-innings, partnership, wicket. Coverage: 1877-03-15 to 2024-03-30. Gender scope: men (players_info has 1 female record to review).

Relationships: matches.Match ID = batting_card/bowling_card/fow_card/partnership_card.Match ID; batting_card.batsman, bowling_card.bowler id, fow_card.player, partnership_card.player1/2 = players.player_id

Not ball-by-ball. No chase analysis. Fields are missing by era.

## Men's IPL (`datasets/ipl/`)

Indian Premier League (men). Granularity: delivery, match, player-season, team-season, team-phase-season, venue. Coverage: 2008-04-18 to 2026-05-31 (men's IPL). Gender scope: men; files also contain WPL rows, removed by row_filter.

Relationships: matches.match_id = deliveries.match_id; deliveries.batter_id/bowler_id = players.cricsheet_id = batting.batter_id/bowling.bowler_id; team names -> team_names.current_name; matches.venue -> venues.venue_as_recorded -> venues master (Phase 2)

WPL rows exist in every table; filter on league, never on team name.

## ODI Cricket (`datasets/odi/`)

All men's ODIs in file (includes World Cup matches). Granularity: delivery. Coverage: 2002-12-29 to 2023-06-09. Gender scope: men (not verifiable from columns).

Relationships: match_id only; ODI World Cup matches overlap by date + team pair (Phase 2)



## ODI World Cup (`datasets/odi_wc/`)

ICC Men's Cricket World Cup. Granularity: match, delivery. Coverage: 2003-02-09 to 2023-11-19. Gender scope: men.

Relationships: Match_Dataset.match_id = Ball_by_Ball Dataset.match_id

CSV holds 241 matches; the JSON folder lists 265.

## Men's T20I (`datasets/t20i/`)

All men's T20Is in file (includes T20 World Cup matches). Granularity: delivery. Coverage: 2005-02-17 to 2023-08-22. Gender scope: men (not verifiable from columns).

Relationships: Match ID only; T20 World Cup matches identified by date + team pair (Phase 2)



## Men's T20 World Cup (`datasets/t20_wc/`)

ICC Men's T20 World Cup. Granularity: delivery, match, player-edition, team-edition, venue. Coverage: 2007-09-11 to 2026-03-08 (men's editions). Gender scope: men; files also contain women's rows, removed by row_filter.

Relationships: matches.match_id = deliveries.match_id; deliveries.batter_id/bowler_id = players.cricsheet_id; matches.venue -> venues.venue_as_recorded -> venues master (Phase 2)

Women's rows exist in every table; filter on competition.

## Venue Master (`datasets/venues/`)

all. Granularity: venue. Coverage: not applicable. Gender scope: not applicable.

Relationships: venue names from every dataset map to venue_id by entity resolution (Phase 2)



## File inventory (from `outputs/metadata`)

| dataset | file | rows | columns | granularity | rows after men-only filter |
|---|---|---|---|---|---|
| test | test/test_Matches_Data.csv | 2537 | 40 | match |  |
| test | test/test_Batting_Card.csv | 101574 | 13 | batter-innings |  |
| test | test/test_Bowling_Card.csv | 49120 | 16 | bowler-innings |  |
| test | test/test_Fow_Card.csv | 78728 | 7 | wicket |  |
| test | test/test_Partnership_Card.csv | 81223 | 13 | partnership |  |
| test | test/players_info.csv | 6701 | 11 | player |  |
| ipl | ipl/deliveries.csv | 316388 | 46 | delivery | 295732 |
| ipl | ipl/matches.csv | 1331 | 35 | match | 1243 |
| ipl | ipl/players.csv | 945 | 8 | player | 809 |
| ipl | ipl/team_names.csv | 25 | 6 | team | 19 |
| ipl | ipl/batting.csv | 3232 | 17 | player-season | 2957 |
| ipl | ipl/bowling.csv | 2396 | 17 | player-season | 2200 |
| ipl | ipl/teams_season.csv | 186 | 17 | team-season | 166 |
| ipl | ipl/team_phase_season.csv | 558 | 14 | team-phase-season | 498 |
| ipl | ipl/venues.csv | 47 | 7 | venue | 41 |
| ipl | ipl/data_dictionary.csv | 181 | 6 | reference |  |
| ipl | ipl/changelog.csv | 3 | 8 | reference |  |
| odi | odi/ODI_ball_by_ball_updated.csv | 1424268 | 22 | delivery |  |
| odi_wc | odi_wc/Match_Dataset.csv | 241 | 32 | match |  |
| odi_wc | odi_wc/Ball_by_Ball Dataset.csv | 129397 | 28 | delivery |  |
| t20i | t20i/ball_by_ball_it20.csv | 425119 | 35 | delivery |  |
| t20_wc | t20_wc/deliveries.csv | 120552 | 47 | delivery | 76446 |
| t20_wc | t20_wc/matches.csv | 523 | 37 | match | 334 |
| t20_wc | t20_wc/batting.csv | 2701 | 17 | player-edition | 1689 |
| t20_wc | t20_wc/bowling.csv | 1891 | 17 | player-edition | 1195 |
| t20_wc | t20_wc/teams_season.csv | 232 | 17 | team-edition | 144 |
| t20_wc | t20_wc/editions.csv | 20 | 10 | edition | 10 |
| t20_wc | t20_wc/venues.csv | 81 | 7 | venue | 44 |
| t20_wc | t20_wc/players.csv | 1325 | 8 | player | 903 |
| t20_wc | t20_wc/data_dictionary.csv | 174 | 6 | reference |  |
| t20_wc | t20_wc/changelog.csv | 2 | 8 | reference |  |
| venues | venues/venues_master.csv | 245 | 16 | venue |  |