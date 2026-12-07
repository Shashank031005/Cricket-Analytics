import { useEffect, useState } from 'react'
import useApi from '../hooks/useApi.js'
import { get, post } from '../services/api.js'
import Chart from '../components/Chart.jsx'
import { Card, Grid, Select, Status, Table, Tabs } from '../components/ui.jsx'
import { axis, line } from '../charts/helpers.js'
import { COLORS, FORMAT_LABELS } from '../utils/format.js'

const BALL = Object.entries(FORMAT_LABELS).filter(([k]) => k !== 'test').map(([value, label]) => ({ value, label }))
const PLAYER_METRICS = ['average', 'strike_rate', 'boundary_pct', 'dot_pct', 'consistency_cv', 'economy', 'wickets']
const TEAM_METRICS = ['mean_score', 'run_rate', 'boundary_pct', 'dot_pct', 'wickets_lost_per_innings', 'consistency_cv', 'chase_success']

export default function Comparison() {
  const [tab, setTab] = useState('players')
  return (
    <>
      <h1>Comparison Studio</h1>
      <p className="subtitle">Compare within a format only: scoring conditions differ too much across formats for raw player comparisons.</p>
      <Tabs tabs={[{ id: 'players', label: 'Players' }, { id: 'teams', label: 'Teams' }, { id: 'formats', label: 'Formats' }, { id: 'venues', label: 'Venues' }]} active={tab} onChange={setTab} />
      {tab === 'players' && <Players />}
      {tab === 'teams' && <Teams />}
      {tab === 'formats' && <Formats />}
      {tab === 'venues' && <Venues />}
    </>
  )
}

function metricChart(rows, key, metrics, title) {
  return metrics.filter((m) => rows.some((r) => r[m] !== undefined && r[m] !== null)).map((m) => (
    <Card key={m} title={m.replaceAll('_', ' ')}><Chart height={240} data={[{ type: 'bar', x: rows.map((r) => r[key]), y: rows.map((r) => r[m]), marker: { color: COLORS.inn1 } }]} layout={{ margin: { t: 20 } }} /></Card>
  ))
}

function Players() {
  const [fmt, setFmt] = useState('ipl')
  const [q, setQ] = useState('')
  const [hits, setHits] = useState([])
  const [picked, setPicked] = useState([])
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [trend, setTrend] = useState([])
  useEffect(() => { setPicked([]); setResult(null) }, [fmt])
  const search = () => get(`/players/search?format=${fmt}&q=${encodeURIComponent(q)}`).then(setHits).catch((e) => setError(e.message))
  const compare = () => {
    setError(null)
    post('/players/compare', { names: picked, format: fmt }).then(setResult).catch((e) => setError(e.message))
    Promise.all(picked.map((n) => get(`/players/trend?format=${fmt}&name=${encodeURIComponent(n)}`).then((t) => ({ n, t })))).then(setTrend)
  }
  return (
    <>
      <div className="toolbar">
        <Select label="Format" value={fmt} onChange={setFmt} options={BALL} />
        <label className="field"><span>Search player (min 2 letters)</span><input value={q} onChange={(e) => setQ(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && search()} /></label>
        <button className="btn" onClick={search} disabled={q.length < 2}>Search</button>
        <button className="btn secondary" onClick={compare} disabled={picked.length === 0}>Compare {picked.length || ''}</button>
      </div>
      {error && <div className="status error">{error}</div>}
      <Card title="Search results (click to add, up to 6)">
        {hits.map((h) => <button key={h.player} className="btn secondary" style={{ margin: 3 }} onClick={() => !picked.includes(h.player) && picked.length < 6 && setPicked([...picked, h.player])}>{h.player} ({h.balls_faced} balls)</button>)}
        <p className="note">Selected: {picked.join(', ') || 'none'} <button className="btn secondary" onClick={() => setPicked([])}>clear</button></p>
      </Card>
      {result && (
        <>
          <Card title="Statistics" note={`Players below ${result.min_balls_for_ranking} balls are flagged sample_ok = false. ${result.note}`}><Table rows={result.players} /></Card>
          <Card title="Percentiles among qualified players in this format"><Table rows={result.players.map((p) => ({ player: p.player, ...p.percentiles }))} /></Card>
          <Grid>{metricChart(result.players, 'player', PLAYER_METRICS)}</Grid>
          <Card title="Strike rate by season"><Chart data={trend.map(({ n, t }) => line(t.filter((r) => r.balls >= 60), 'season', 'strike_rate', n))} layout={{ xaxis: axis('Season'), yaxis: axis('Strike rate') }} /></Card>
          <Card title="Radar (min-max scaled within the selection)"><Radar rows={result.players} metrics={['average', 'strike_rate', 'boundary_pct']} /></Card>
        </>
      )}
    </>
  )
}

function Radar({ rows, metrics }) {
  const range = (m) => { const v = rows.map((r) => r[m]).filter((x) => x !== undefined && x !== null); return [Math.min(...v), Math.max(...v)] }
  const data = rows.map((r) => ({ type: 'scatterpolar', fill: 'toself', name: r.player, theta: [...metrics, metrics[0]], r: [...metrics, metrics[0]].map((m) => { const [lo, hi] = range(m); return hi === lo ? 0.5 : (r[m] - lo) / (hi - lo) }) }))
  return <Chart data={data} layout={{ polar: { radialaxis: { range: [0, 1], showticklabels: false } } }} height={360} />
}

function Teams() {
  const [fmt, setFmt] = useState('ipl')
  const list = useApi(`/teams/list?format=${fmt}`)
  const [picked, setPicked] = useState([])
  const [result, setResult] = useState(null)
  useEffect(() => { setPicked([]); setResult(null) }, [fmt])
  const compare = () => post('/teams/compare', { names: picked, format: fmt }).then(setResult)
  return (
    <>
      <div className="toolbar"><Select label="Format" value={fmt} onChange={setFmt} options={BALL} /><button className="btn" disabled={picked.length === 0} onClick={compare}>Compare {picked.length || ''}</button></div>
      <Status state={list}>{(d) => <Card title="Teams (click to select)">{d.map((t) => <button key={t.team} className={picked.includes(t.team) ? 'btn' : 'btn secondary'} style={{ margin: 3 }} onClick={() => setPicked(picked.includes(t.team) ? picked.filter((x) => x !== t.team) : [...picked, t.team].slice(0, 6))}>{t.team}</button>)}</Card>}</Status>
      {result && <><Card title="Team statistics" note="Chase success shown only with at least 10 chases."><Table rows={result.teams} /></Card><Grid>{metricChart(result.teams.filter((t) => !t.error), 'team', TEAM_METRICS)}</Grid></>}
    </>
  )
}

function Formats() {
  const state = useApi('/teams/formats')
  return <Status state={state}>{(d) => (
    <>
      <Card title="Format variants" note={d.notes.join(' ')}><Table rows={d.summary} /></Card>
      <Grid>{['run_rate', 'boundary_pct', 'dot_pct', 'mean_first_innings'].map((m) => (
        <Card key={m} title={m.replaceAll('_', ' ')}><Chart height={260} data={[{ type: 'bar', x: d.summary.map((r) => r.variant), y: d.summary.map((r) => r[m]), marker: { color: COLORS.inn1 } }]} /></Card>
      ))}</Grid>
      <Card title="Run rate by season"><Chart data={Object.entries(d.run_rate_by_season).map(([k, rows]) => line(rows, 'season', 'run_rate', k))} layout={{ yaxis: axis('Runs per over') }} /></Card>
      <Card title="Statistical tests (first-innings totals)" note="Welch t-test and Mann-Whitney U; Cohen's d is the standardised difference."><Table rows={d.tests} /></Card>
    </>
  )}</Status>
}

function Venues() {
  const [fmt, setFmt] = useState('ipl')
  const list = useApi(`/venues?format=${fmt}`)
  const [picked, setPicked] = useState([])
  const [result, setResult] = useState(null)
  useEffect(() => { setPicked([]); setResult(null) }, [fmt])
  const compare = () => post(`/venues/compare?format=${fmt}`, picked).then(setResult)
  return (
    <>
      <div className="toolbar"><Select label="Format" value={fmt} onChange={setFmt} options={BALL} /><button className="btn" disabled={picked.length === 0} onClick={compare}>Compare {picked.length || ''}</button></div>
      <Status state={list}>{(d) => <Card title="Venues mapped with 8+ matches" note="Only venues matched to the venue master with high confidence appear.">{d.map((v) => <button key={v.venue_id} className={picked.includes(v.venue_id) ? 'btn' : 'btn secondary'} style={{ margin: 3 }} onClick={() => setPicked(picked.includes(v.venue_id) ? picked.filter((x) => x !== v.venue_id) : [...picked, v.venue_id].slice(0, 6))}>{v.venue} ({v.matches})</button>)}</Card>}</Status>
      {result && (
        <>
          <Card title="Venue comparison" note={result.note}><Table rows={result.venues.map(({ validated, ...r }) => ({ ...r, geography_validated: validated?.geography, boundaries_validated: validated?.boundaries, pitch_validated: validated?.pitch }))} /></Card>
          <Grid>{metricChart(result.venues.filter((v) => !v.error), 'venue', ['mean_first_innings', 'chase_success', 'boundary_avg_m', 'elevation_m'])}</Grid>
        </>
      )}
    </>
  )
}
