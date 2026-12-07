import { useState } from 'react'
import useApi from '../hooks/useApi.js'
import Chart from '../components/Chart.jsx'
import { Card, Grid, Metric, Metrics, NumberField, Select, Status, Table, Tabs } from '../components/ui.jsx'
import { axis, bars, histTrace, kv, line } from '../charts/helpers.js'
import { COLORS, FORMAT_LABELS, pct } from '../utils/format.js'

const BALL_TABS = ['overview', 'matches', 'innings', 'over_progression', 'phases', 'trends', 'batting', 'bowling', 'match_relative', 'venues', 'chase']
const LABEL = { overview: 'Overview', matches: 'Matches', innings: 'Innings', over_progression: 'Scoring by over', phases: 'Phases', trends: 'Trends', batting: 'Batting', bowling: 'Bowling', match_relative: 'Match-relative', venues: 'Venues', chase: 'Chases' }
const TEST_TABS = [{ id: 'matches', label: 'Matches' }, { id: 'scores', label: 'Scores' }, { id: 'batting', label: 'Batting' }, { id: 'bowling', label: 'Bowling' }, { id: 'partnerships', label: 'Partnerships' }, { id: 'players', label: 'Match-relative' }]

export default function Analytics() {
  const [fmt, setFmt] = useState('ipl')
  const [tab, setTab] = useState('overview')
  const [from, setFrom] = useState('')
  const [to, setTo] = useState('')
  const isTest = fmt === 'test'
  const tabs = isTest ? TEST_TABS : BALL_TABS.map((t) => ({ id: t, label: LABEL[t] }))
  const active = tabs.some((t) => t.id === tab) ? tab : tabs[0].id
  const query = isTest ? '/analytics/test/eda' : `/analytics/${fmt}/${active}${from || to ? `?${from ? `season_from=${from}` : ''}${from && to ? '&' : ''}${to ? `season_to=${to}` : ''}` : ''}`
  const state = useApi(query)
  return (
    <>
      <h1>Analytics</h1>
      <p className="subtitle">{isTest ? 'Test cricket has no ball-by-ball data: analysis stops at match, innings, batter, bowler and partnership level.' : 'Ball-by-ball analysis with legal-ball handling and phase definitions per format.'}</p>
      <div className="toolbar">
        <Select label="Format" value={fmt} onChange={(v) => { setFmt(v); setTab(v === 'test' ? 'matches' : 'overview') }} options={Object.entries(FORMAT_LABELS).map(([value, label]) => ({ value, label }))} />
        {!isTest && <><NumberField label="Season from" value={from} onChange={setFrom} /><NumberField label="Season to" value={to} onChange={setTo} /></>}
      </div>
      <Tabs tabs={tabs} active={active} onChange={setTab} />
      <Status state={state}>{(d) => (isTest ? <TestView d={d} tab={active} /> : <BallView d={d} tab={active} fmt={fmt} />)}</Status>
    </>
  )
}

function BallView({ d, tab, fmt }) {
  if (tab === 'overview') return (
    <>
      <Metrics>
        <Metric label="Matches" value={d.matches.toLocaleString()} /><Metric label="Deliveries" value={d.deliveries.toLocaleString()} />
        <Metric label="Teams" value={d.teams} /><Metric label="Batters / bowlers" value={`${d.batters} / ${d.bowlers}`} />
        <Metric label="Coverage" value={`${d.date_min.slice(0, 4)}-${d.date_max.slice(0, 4)}`} hint={`${d.date_min} to ${d.date_max}`} />
        <Metric label="Duplicate rows" value={d.duplicate_rows} />
      </Metrics>
      <Card title="Columns with missing values (share of rows)"><Table rows={kv(d.missing_share).map((r) => ({ column: r.k, missing_share: r.v }))} /></Card>
    </>
  )
  if (tab === 'matches') return (
    <>
      <Grid>
        <Card title="Matches per season"><Chart data={[bars(d.matches_per_season, 'season', 'matches', 'Matches')]} layout={{ xaxis: axis('Season'), yaxis: axis('Matches') }} /></Card>
        <Card title="Most active teams"><Chart data={[{ type: 'bar', orientation: 'h', x: d.top_teams.map((r) => r.matches).reverse(), y: d.top_teams.map((r) => r.team).reverse(), marker: { color: COLORS.inn1 } }]} layout={{ margin: { l: 150 } }} height={420} /></Card>
      </Grid>
      <Grid>
        <Card title="Results"><Chart data={[{ type: 'pie', labels: Object.keys(d.result_distribution), values: Object.values(d.result_distribution), hole: 0.45 }]} /></Card>
        <Card title="Toss and batting first">
          {d.toss_decision && Object.keys(d.toss_decision).length > 0 && <Chart data={[{ type: 'pie', labels: Object.keys(d.toss_decision), values: Object.values(d.toss_decision), hole: 0.45 }]} height={240} />}
          {d.toss_winner_wins_match && <p>Toss winner won {pct(d.toss_winner_wins_match.rate)} of {d.toss_winner_wins_match.matches} decided matches.</p>}
          {d.batting_first_win_rate && <p>Team batting first won {pct(d.batting_first_win_rate.rate)} of {d.batting_first_win_rate.matches} valid matches.</p>}
        </Card>
      </Grid>
    </>
  )
  if (tab === 'innings') return (
    <>
      <Grid>
        <Card title="Innings total distribution"><Chart data={[histTrace(d.score_hist[1], 'Innings 1', COLORS.inn1), histTrace(d.score_hist[2], 'Innings 2', COLORS.inn2)]} layout={{ barmode: 'overlay', xaxis: axis('Runs'), yaxis: axis('Innings') }} /></Card>
        <Card title="Score spread by innings"><Chart data={[{ type: 'box', y: d.score_boxplot[1], name: 'Innings 1', marker: { color: COLORS.inn1 } }, { type: 'box', y: d.score_boxplot[2], name: 'Innings 2', marker: { color: COLORS.inn2 } }]} layout={{ yaxis: axis('Runs') }} /></Card>
      </Grid>
      <Card title="Mean innings total by season"><Chart data={[1, 2].map((k) => line(d.mean_score_by_season.filter((r) => r.innings === k), 'season', 'runs', `Innings ${k}`, k === 1 ? COLORS.inn1 : COLORS.inn2))} layout={{ yaxis: axis('Mean runs') }} /></Card>
      <Card title="Summary"><Table rows={[1, 2].map((k) => ({ innings: k, ...d.score_summary[k] }))} /></Card>
    </>
  )
  if (tab === 'over_progression') return (
    <Grid>
      <Card title="Mean runs per over"><Chart data={[1, 2].map((k) => line(d.filter((r) => r.innings === k), 'over', 'runs', `Innings ${k}`, k === 1 ? COLORS.inn1 : COLORS.inn2))} layout={{ xaxis: axis('Over'), yaxis: axis('Runs') }} /></Card>
      <Card title="Mean wickets per over"><Chart data={[1, 2].map((k) => line(d.filter((r) => r.innings === k), 'over', 'wickets', `Innings ${k}`, k === 1 ? COLORS.inn1 : COLORS.inn2))} layout={{ xaxis: axis('Over'), yaxis: axis('Wickets') }} /></Card>
      <Card title="Cumulative scoring"><Chart data={[1, 2].map((k) => line(d.filter((r) => r.innings === k), 'over', 'cum_runs', `Innings ${k}`, k === 1 ? COLORS.inn1 : COLORS.inn2))} layout={{ xaxis: axis('Over'), yaxis: axis('Runs') }} /></Card>
    </Grid>
  )
  if (tab === 'phases') {
    const rows = d.filter((r) => r.phase !== 'other')
    return (
      <>
        <Grid>
          {['run_rate', 'boundary_pct', 'dot_pct', 'wickets_per_over'].map((m) => (
            <Card key={m} title={m.replaceAll('_', ' ')}><Chart data={[1, 2].map((k) => ({ type: 'bar', name: `Innings ${k}`, x: ['powerplay', 'middle', 'death'], y: ['powerplay', 'middle', 'death'].map((p) => rows.find((r) => r.phase === p && r.innings === k)?.[m]), marker: { color: k === 1 ? COLORS.inn1 : COLORS.inn2 } }))} layout={{ barmode: 'group' }} /></Card>
          ))}
        </Grid>
        <Card title="Phase table"><Table rows={rows} /></Card>
      </>
    )
  }
  if (tab === 'trends') return (
    <Grid>
      {[['run_rate', 'Run rate (runs per over)'], ['boundary_pct', 'Boundary share of balls (%)'], ['six_per_match', 'Sixes per match'], ['dot_pct', 'Dot-ball share (%)'], ['wickets_per_match', 'Wickets per match']].map(([k, t]) => (
        <Card key={k} title={t}><Chart data={[line(d, 'season', k, t, COLORS.accent)]} layout={{ xaxis: axis('Season') }} /></Card>
      ))}
    </Grid>
  )
  if (tab === 'batting') return (
    <>
      <p className="note">Qualification: at least {d.min_balls} balls and {d.min_innings} innings ({d.qualified_batters} of {d.total_batters} batters).</p>
      <Grid>
        <Card title="Average vs strike rate (qualified batters)"><Chart data={[{ type: 'scatter', mode: 'markers', text: d.scatter.map((r) => r.batter), x: d.scatter.map((r) => r.average), y: d.scatter.map((r) => r.strike_rate), marker: { size: d.scatter.map((r) => Math.sqrt(r.runs) / 4), color: COLORS.inn1, opacity: 0.6 } }]} layout={{ xaxis: axis('Average'), yaxis: axis('Strike rate') }} /></Card>
        <Card title="Strike-rate distribution"><Chart data={[histTrace(d.strike_rate_hist, 'Batters', COLORS.inn2)]} layout={{ xaxis: axis('Strike rate'), yaxis: axis('Batters') }} /></Card>
        <Card title="Runs per innings distribution (log scale)"><Chart data={[histTrace(d.innings_runs_hist, 'Innings', COLORS.inn1)]} layout={{ yaxis: { type: 'log', title: { text: 'Innings' } }, xaxis: axis('Runs') }} /></Card>
        <Card title="Dismissal types"><Chart data={[{ type: 'bar', x: Object.keys(d.dismissal_types), y: Object.values(d.dismissal_types), marker: { color: COLORS.bad } }]} /></Card>
      </Grid>
      <Card title="Top run scorers"><Table rows={d.top_runs} /></Card>
      <Card title="Highest strike rates"><Table rows={d.top_strike_rate} /></Card>
      <Card title="Most consistent (lowest coefficient of variation)"><Table rows={d.most_consistent} /></Card>
    </>
  )
  if (tab === 'bowling') return (
    <>
      <p className="note">Qualification: at least {d.min_balls} balls ({d.qualified_bowlers} of {d.total_bowlers} bowlers).</p>
      <Grid>
        <Card title="Economy vs bowling strike rate"><Chart data={[{ type: 'scatter', mode: 'markers', text: d.scatter.map((r) => r.bowler), x: d.scatter.map((r) => r.strike_rate), y: d.scatter.map((r) => r.economy), marker: { size: d.scatter.map((r) => Math.sqrt(r.wickets) * 2 + 4), color: COLORS.good, opacity: 0.6 } }]} layout={{ xaxis: axis('Balls per wicket'), yaxis: axis('Economy') }} /></Card>
        <Card title="Economy distribution"><Chart data={[histTrace(d.economy_hist, 'Bowlers', COLORS.inn1)]} layout={{ xaxis: axis('Economy'), yaxis: axis('Bowlers') }} /></Card>
        <Card title="Wickets per bowler innings"><Chart data={[{ type: 'bar', x: Object.keys(d.wickets_per_innings_hist), y: Object.values(d.wickets_per_innings_hist), marker: { color: COLORS.inn2 } }]} /></Card>
        <Card title="Wicket types"><Chart data={[{ type: 'pie', labels: Object.keys(d.wicket_types), values: Object.values(d.wicket_types), hole: 0.4 }]} /></Card>
      </Grid>
      <Card title="Most wickets"><Table rows={d.top_wickets} /></Card>
      <Card title="Best economy"><Table rows={d.best_economy} /></Card>
    </>
  )
  if (tab === 'match_relative') return (
    <Card title="Runs relative to batting peers in the same innings" note={`Mean z-score of runs within the same innings; minimum ${d.min_innings} innings; ${d.players} qualifying players.`}><Table rows={d.top_relative_runs} /></Card>
  )
  if (tab === 'venues') return (
    <>
      <Metrics>
        <Metric label="Matches" value={d.matches_total} /><Metric label="Mapped to venue master" value={d.matches_with_mapped_venue} />
        <Metric label="Venues mapped" value={d.venues_mapped} /><Metric label="With 8+ matches" value={d.venues_with_8plus_matches} />
        <Metric label="With validated boundaries" value={d.venues_with_validated_boundaries} />
      </Metrics>
      <Card title="Highest-scoring venues (first innings)"><Table rows={d.top_scoring} /></Card>
      <Card title="Lowest-scoring venues"><Table rows={d.lowest_scoring} /></Card>
    </>
  )
  if (tab === 'chase') return (
    !d.chases ? <div className="status">No chase data for this format.</div> : (
      <>
        <Metrics><Metric label="Valid chases" value={d.chases} /><Metric label="Chase success" value={pct(d.success_rate)} /></Metrics>
        <Grid>
          <Card title="Chase success by target"><Chart data={[line(d.by_target_bin, 'tbin', 'rate', 'Success', COLORS.good)]} layout={{ xaxis: axis('Target (bin start)'), yaxis: { title: { text: 'Success rate' }, range: [0, 1] } }} /></Card>
          <Card title="Chase success by season"><Chart data={[line(d.by_season, 'season', 'rate', 'Success', COLORS.good)]} layout={{ yaxis: { range: [0, 1] } }} /></Card>
        </Grid>
      </>
    )
  )
  return null
}

function TestView({ d, tab }) {
  if (tab === 'matches') return (
    <>
      <Metrics><Metric label="Matches" value={d.matches} /><Metric label="Years" value={`${d.year_range[0]}-${d.year_range[1]}`} /><Metric label="Toss winner wins" value={pct(d.toss_winner_wins_match.rate)} hint={`${d.toss_winner_wins_match.matches} decided matches`} /></Metrics>
      <Grid>
        <Card title="Matches per decade"><Chart data={[bars(d.matches_per_decade, 'decade', 'matches', 'Matches')]} /></Card>
        <Card title="Draw rate by decade"><Chart data={[line(d.draw_rate_by_decade, 'decade', 'draw', 'Draw rate', COLORS.neutral)]} layout={{ yaxis: { range: [0, 1] } }} /></Card>
        <Card title="Results"><Chart data={[{ type: 'pie', labels: Object.keys(d.result_distribution), values: Object.values(d.result_distribution), hole: 0.45 }]} /></Card>
        <Card title="Matches by host country"><Chart data={[bars(d.matches_by_country, 'country', 'matches', 'Matches', COLORS.inn2)]} /></Card>
      </Grid>
      <Card title="Win rates (teams with most matches)"><Table rows={d.team_win_rate} /></Card>
    </>
  )
  if (tab === 'scores') return (
    <Grid>
      <Card title="Team innings totals"><Chart data={[histTrace(d.innings_scores.hist, 'Innings', COLORS.inn1)]} layout={{ xaxis: axis('Runs'), yaxis: axis('Innings') }} /></Card>
      <Card title="Mean total by decade"><Chart data={[line(d.innings_scores.mean_by_decade, 'decade', 'runs', 'Mean', COLORS.inn2)]} /></Card>
      <Card title="Spread by decade"><Chart data={Object.entries(d.innings_scores.boxplot_by_decade).map(([k, v]) => ({ type: 'box', y: v, name: k }))} layout={{ showlegend: false }} height={380} /></Card>
    </Grid>
  )
  if (tab === 'batting') return (
    <>
      <p className="note">Balls faced are recorded for {pct(d.batting.balls_available_share)} of batting-card rows; strike-rate analysis is not offered for Test cricket.</p>
      <Grid>
        <Card title="Runs per innings"><Chart data={[histTrace(d.batting.innings_runs_hist, 'Innings', COLORS.inn1)]} layout={{ yaxis: { type: 'log' } }} /></Card>
        <Card title="Mean runs by decade"><Chart data={[line(d.batting.mean_runs_by_decade, 'decade', 'runs', 'Mean', COLORS.inn2)]} /></Card>
        <Card title="Dismissals"><Chart data={[{ type: 'pie', labels: Object.keys(d.batting.dismissals), values: Object.values(d.batting.dismissals), hole: 0.4 }]} /></Card>
      </Grid>
      <Card title="Top run scorers (50+ innings)"><Table rows={d.batting.top_runs} /></Card>
      <Card title="Best averages (80+ innings)"><Table rows={d.batting.top_average} /></Card>
    </>
  )
  if (tab === 'bowling') return (
    <>
      <Card title="Wickets per bowler innings"><Chart data={[{ type: 'bar', x: Object.keys(d.bowling.wickets_per_innings), y: Object.values(d.bowling.wickets_per_innings), marker: { color: COLORS.inn2 } }]} /></Card>
      <Card title="Most wickets (50+ innings)"><Table rows={d.bowling.top_wickets} /></Card>
      <Card title="Best averages (150+ wickets)"><Table rows={d.bowling.best_average} /></Card>
    </>
  )
  if (tab === 'partnerships') return (
    <>
      <Grid>
        <Card title="Mean partnership by wicket"><Chart data={[bars(d.partnerships.by_wicket, 'for wicket', 'mean_runs', 'Mean runs', COLORS.inn2)]} layout={{ xaxis: axis('Wicket'), yaxis: axis('Runs') }} /></Card>
        <Card title="Partnership size distribution"><Chart data={[histTrace(d.partnerships.hist, 'Partnerships', COLORS.inn1)]} layout={{ yaxis: { type: 'log' } }} /></Card>
        <Card title="Mean runs at fall of each wicket"><Chart data={[line(d.fall_of_wickets.mean_runs_at_wicket, 'wicket', 'runs', 'Runs', COLORS.bad)]} /></Card>
      </Grid>
      <Card title="Largest partnerships"><Table rows={d.partnerships.top} /></Card>
    </>
  )
  return <Card title="Runs relative to teammates in the same innings" note={d.match_relative.basis}><Table rows={d.match_relative.top} /></Card>
}
