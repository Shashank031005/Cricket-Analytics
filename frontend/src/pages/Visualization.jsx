import { useState } from 'react'
import useApi from '../hooks/useApi.js'
import Chart from '../components/Chart.jsx'
import { Card, Metric, Metrics, NumberField, Select, Status } from '../components/ui.jsx'
import { axis, histTrace, line } from '../charts/helpers.js'
import { COLORS, FORMAT_LABELS } from '../utils/format.js'

const ANALYSES = [
  { value: 'all', label: 'All Analyses' },
  { value: 'matches', label: 'Matches & Teams' },
  { value: 'innings', label: 'Innings & Scoring' },
  { value: 'batting_bowling', label: 'Batting & Bowling' },
  { value: 'chase', label: 'Chase Success' },
  { value: 'algorithms', label: 'Algorithm Metrics (PySpark)' },
]

const VIZ_TYPES = [
  { value: 'pie', label: 'Pie' },
  { value: 'histogram', label: 'Histogram' },
  { value: 'line', label: 'Line chart' },
  { value: 'heatmap', label: 'Heatmap' },
  { value: 'grouped_bar', label: 'Grouped bar' },
  { value: 'violin', label: 'Violin' },
  { value: 'stacked_area', label: 'Stacked area' },
  { value: 'pareto', label: 'Pareto' },
  { value: 'horizontal_bar', label: 'Horizontal bar' },
  { value: 'box', label: 'Box plot' },
]

const CHARTS = [
  { id: 'result_pie', label: 'Match result distribution', analysis: 'matches', type: 'pie', endpoint: (f, q) => `/analytics/${f}/matches${q}` },
  { id: 'toss_pie', label: 'Toss decision split', analysis: 'matches', type: 'pie', endpoint: (f, q) => `/analytics/${f}/matches${q}` },
  { id: 'wicket_pie', label: 'Wicket dismissal types', analysis: 'batting_bowling', type: 'pie', endpoint: (f, q) => `/analytics/${f}/bowling${q}` },

  { id: 'innings_hist', label: 'Innings score distribution', analysis: 'innings', type: 'histogram', endpoint: (f, q) => `/analytics/${f}/innings${q}` },
  { id: 'sr_hist', label: 'Batter strike rate distribution', analysis: 'batting_bowling', type: 'histogram', endpoint: (f, q) => `/analytics/${f}/batting${q}` },
  { id: 'econ_hist', label: 'Bowler economy distribution', analysis: 'batting_bowling', type: 'histogram', endpoint: (f, q) => `/analytics/${f}/bowling${q}` },

  { id: 'season_rr', label: 'Season run-rate trend', analysis: 'innings', type: 'line', endpoint: (f, q) => `/analytics/${f}/trends${q}` },
  { id: 'over_prog', label: 'Scoring progression by over', analysis: 'innings', type: 'line', endpoint: (f, q) => `/analytics/${f}/over_progression${q}` },
  { id: 'chase_wkt_line', label: 'Chase success by wickets remaining', analysis: 'chase', type: 'line', endpoint: (f) => `/chase/${f}/stats` },

  { id: 'rrr_wkt_heat', label: 'Required rate × Wickets remaining', analysis: 'chase', type: 'heatmap', endpoint: (f) => `/chase/${f}/stats` },
  { id: 'tgt_prog_heat', label: 'Target × Innings progress', analysis: 'chase', type: 'heatmap', endpoint: (f) => `/chase/${f}/stats` },

  { id: 'phase_grouped', label: 'Phase run rate by innings', analysis: 'innings', type: 'grouped_bar', endpoint: (f, q) => `/analytics/${f}/phases${q}` },
  { id: 'spark_grouped', label: 'PySpark ML accuracy & ROC-AUC', analysis: 'algorithms', type: 'grouped_bar', endpoint: () => '/mining/spark' },

  { id: 'innings_violin', label: 'Innings 1 vs 2 score violin', analysis: 'innings', type: 'violin', endpoint: (f, q) => `/analytics/${f}/innings${q}` },
  { id: 'batter_violin', label: 'Top batters run spread (violin)', analysis: 'batting_bowling', type: 'violin', endpoint: (f, q) => `/analytics/${f}/batting${q}` },

  { id: 'cum_area', label: 'Cumulative runs by over (stacked area)', analysis: 'innings', type: 'stacked_area', endpoint: (f, q) => `/analytics/${f}/over_progression${q}` },
  { id: 'phase_area', label: 'Season scoring & boundary trends (area)', analysis: 'innings', type: 'stacked_area', endpoint: (f, q) => `/analytics/${f}/trends${q}` },

  { id: 'batter_pareto', label: 'Top run contributors (Pareto)', analysis: 'batting_bowling', type: 'pareto', endpoint: (f, q) => `/analytics/${f}/batting${q}` },
  { id: 'wicket_pareto', label: 'Dismissal categories (Pareto)', analysis: 'batting_bowling', type: 'pareto', endpoint: (f, q) => `/analytics/${f}/bowling${q}` },

  { id: 'team_hbar', label: 'Most active teams', analysis: 'matches', type: 'horizontal_bar', endpoint: (f, q) => `/analytics/${f}/matches${q}` },
  { id: 'batter_hbar', label: 'Top run-scorers', analysis: 'batting_bowling', type: 'horizontal_bar', endpoint: (f, q) => `/analytics/${f}/batting${q}` },

  { id: 'innings_box', label: 'Innings 1 vs 2 score box plot', analysis: 'innings', type: 'box', endpoint: (f, q) => `/analytics/${f}/innings${q}` },
  { id: 'bowler_box', label: 'Bowler economy spread by top bowlers', analysis: 'batting_bowling', type: 'box', endpoint: (f, q) => `/analytics/${f}/bowling${q}` },
]

const BALL_FORMATS = Object.entries(FORMAT_LABELS)
  .filter(([k]) => k !== 'test')
  .map(([value, label]) => ({ value, label }))

export default function Visualization() {
  const [analysis, setAnalysis] = useState('all')
  const [vizType, setVizType] = useState('pie')
  const [chartId, setChartId] = useState('result_pie')
  const [fmt, setFmt] = useState('ipl')
  const [from, setFrom] = useState('')
  const [to, setTo] = useState('')
  const [inningsFilter, setInningsFilter] = useState('all')

  const matchingCharts = CHARTS.filter(
    (c) => (analysis === 'all' || c.analysis === analysis) && c.type === vizType,
  )
  const fallbackCharts = matchingCharts.length
    ? matchingCharts
    : CHARTS.filter((c) => c.type === vizType)
  const activeChart = fallbackCharts.find((c) => c.id === chartId) || fallbackCharts[0]

  const qs = from || to
    ? `?${from ? `season_from=${from}` : ''}${from && to ? '&' : ''}${to ? `season_to=${to}` : ''}`
    : ''
  const state = useApi(activeChart.endpoint(fmt, qs))

  const handleAnalysisChange = (val) => {
    setAnalysis(val)
    const next = CHARTS.find((c) => (val === 'all' || c.analysis === val) && c.type === vizType)
    if (next) setChartId(next.id)
    else {
      const firstForAnalysis = CHARTS.find((c) => val === 'all' || c.analysis === val)
      if (firstForAnalysis) {
        setVizType(firstForAnalysis.type)
        setChartId(firstForAnalysis.id)
      }
    }
  }

  const handleVizChange = (val) => {
    setVizType(val)
    const next = CHARTS.find((c) => (analysis === 'all' || c.analysis === analysis) && c.type === val)
      || CHARTS.find((c) => c.type === val)
    if (next) setChartId(next.id)
  }

  return (
    <>
      <h1>Interactive Visualization Studio</h1>
      <p className="subtitle">
        Select an analysis domain, choose from all 10 visualization categories, apply format/season/innings filters, and export any chart directly as PNG. Changing chart types reads cached endpoints without rerunning the pipeline.
      </p>

      <Card title="1. Analysis, Visualization Type & Filters">
        <div className="toolbar">
          <Select label="Analysis" value={analysis} onChange={handleAnalysisChange} options={ANALYSES} />
          <Select label="Visualization type" value={vizType} onChange={handleVizChange} options={VIZ_TYPES} />
          <Select
            label="Chart"
            value={activeChart.id}
            onChange={setChartId}
            options={fallbackCharts.map((c) => ({ value: c.id, label: c.label }))}
          />
        </div>
        <div className="toolbar">
          <Select label="Format" value={fmt} onChange={setFmt} options={BALL_FORMATS} />
          <NumberField label="Season from" value={from} onChange={setFrom} />
          <NumberField label="Season to" value={to} onChange={setTo} />
          <Select
            label="Innings filter"
            value={inningsFilter}
            onChange={setInningsFilter}
            options={[
              { value: 'all', label: 'All innings' },
              { value: '1', label: 'Innings 1' },
              { value: '2', label: 'Innings 2' },
            ]}
          />
        </div>
      </Card>

      <Status state={state}>
        {(d) => <RenderChart chart={activeChart} d={d} fmt={fmt} inningsFilter={inningsFilter} />}
      </Status>
    </>
  )
}

function RenderChart({ chart, d, fmt, inningsFilter }) {
  const innList = inningsFilter === 'all' ? [1, 2] : [Number(inningsFilter)]
  let data = []
  let layout = {}
  let summary = []

  if (chart.id === 'result_pie') {
    const dist = d.result_distribution || {}
    data = [{ type: 'pie', labels: Object.keys(dist), values: Object.values(dist), hole: 0.4 }]
    summary = [{ label: 'Total matches', value: Object.values(dist).reduce((a, b) => a + b, 0) }]
  } else if (chart.id === 'toss_pie') {
    const dist = d.toss_decision || {}
    data = [{ type: 'pie', labels: Object.keys(dist), values: Object.values(dist), hole: 0.4 }]
  } else if (chart.id === 'wicket_pie') {
    const dist = d.wicket_types || {}
    data = [{ type: 'pie', labels: Object.keys(dist), values: Object.values(dist), hole: 0.4 }]
  } else if (chart.id === 'innings_hist') {
    data = innList.map((k) => histTrace(d.score_hist[k], `Innings ${k}`, k === 1 ? COLORS.inn1 : COLORS.inn2))
    layout = { barmode: 'overlay', xaxis: axis('Runs'), yaxis: axis('Innings count') }
  } else if (chart.id === 'sr_hist') {
    data = [histTrace(d.strike_rate_hist, 'Strike rate', COLORS.inn1)]
    layout = { xaxis: axis('Strike rate'), yaxis: axis('Batters') }
  } else if (chart.id === 'econ_hist') {
    data = [histTrace(d.economy_hist, 'Economy rate', COLORS.inn2)]
    layout = { xaxis: axis('Economy'), yaxis: axis('Bowlers') }
  } else if (chart.id === 'season_rr') {
    data = [line(d, 'season', 'run_rate', 'Run rate', COLORS.accent)]
    layout = { xaxis: axis('Season'), yaxis: axis('Runs per over') }
  } else if (chart.id === 'over_prog') {
    data = innList.map((k) => line(d.filter((r) => r.innings === k), 'over', 'runs', `Innings ${k}`, k === 1 ? COLORS.inn1 : COLORS.inn2))
    layout = { xaxis: axis('Over'), yaxis: axis('Mean runs') }
  } else if (chart.id === 'chase_wkt_line') {
    data = [line(d.by_wickets_remaining, 'wickets_remaining', 'rate', 'Chase success rate', COLORS.good)]
    layout = { xaxis: axis('Wickets remaining'), yaxis: { title: { text: 'Success rate' }, range: [0, 1] } }
  } else if (chart.id === 'rrr_wkt_heat' || chart.id === 'tgt_prog_heat') {
    const rows = chart.id === 'rrr_wkt_heat' ? d.heatmap_rrr_wickets : d.heatmap_target_progress
    const xKey = chart.id === 'rrr_wkt_heat' ? 'wickets_remaining' : 'progress_band'
    const yKey = chart.id === 'rrr_wkt_heat' ? 'rrr' : 'target_band'
    const xs = [...new Set(rows.map((r) => r[xKey]))]
    const ys = [...new Set(rows.map((r) => r[yKey]))]
    const z = ys.map((yy) => xs.map((xx) => rows.find((r) => r[xKey] === xx && r[yKey] === yy)?.rate ?? null))
    const text = ys.map((yy) => xs.map((xx) => { const r = rows.find((q) => q[xKey] === xx && q[yKey] === yy); return r ? `${(r.rate * 100).toFixed(0)}% (n=${r.n})` : '' }))
    data = [{ type: 'heatmap', x: xs, y: ys, z, text, texttemplate: '%{text}', colorscale: 'RdYlGn', zmin: 0, zmax: 1 }]
    layout = { xaxis: axis(xKey.replaceAll('_', ' ')), yaxis: axis(yKey.replaceAll('_', ' ')) }
  } else if (chart.id === 'phase_grouped') {
    const rows = d.filter((r) => r.phase !== 'other')
    data = innList.map((k) => ({
      type: 'bar',
      name: `Innings ${k}`,
      x: ['powerplay', 'middle', 'death'],
      y: ['powerplay', 'middle', 'death'].map((p) => rows.find((r) => r.phase === p && r.innings === k)?.run_rate),
      marker: { color: k === 1 ? COLORS.inn1 : COLORS.inn2 },
    }))
    layout = { barmode: 'group', xaxis: axis('Phase'), yaxis: axis('Run rate') }
  } else if (chart.id === 'spark_grouped') {
    const models = d.classification?.[fmt]?.models || {}
    const names = Object.keys(models)
    data = [
      { type: 'bar', name: 'Accuracy', x: names, y: names.map((n) => models[n].accuracy), marker: { color: COLORS.inn1 } },
      { type: 'bar', name: 'ROC-AUC', x: names, y: names.map((n) => models[n].roc_auc), marker: { color: COLORS.good } },
    ]
    layout = { barmode: 'group', yaxis: { title: { text: 'Score' }, range: [0, 1] } }
  } else if (chart.id === 'innings_violin') {
    data = innList.map((k) => ({
      type: 'violin',
      y: d.score_boxplot[k],
      name: `Innings ${k}`,
      box: { visible: true },
      meanline: { visible: true },
      marker: { color: k === 1 ? COLORS.inn1 : COLORS.inn2 },
    }))
    layout = { yaxis: axis('Runs') }
  } else if (chart.id === 'batter_violin') {
    const rows = (d.top_runs || []).slice(0, 30)
    data = [{ type: 'violin', y: rows.map((r) => r.runs), name: 'Top 30 batters (runs)', box: { visible: true }, meanline: { visible: true }, marker: { color: COLORS.accent } }]
    layout = { yaxis: axis('Career runs') }
  } else if (chart.id === 'cum_area') {
    data = innList.map((k) => {
      const sub = d.filter((r) => r.innings === k)
      return { type: 'scatter', mode: 'lines', stackgroup: 'one', name: `Innings ${k}`, x: sub.map((r) => r.over), y: sub.map((r) => r.cum_runs), line: { color: k === 1 ? COLORS.inn1 : COLORS.inn2 } }
    })
    layout = { xaxis: axis('Over'), yaxis: axis('Cumulative runs') }
  } else if (chart.id === 'phase_area') {
    data = [
      { type: 'scatter', mode: 'lines', stackgroup: 'one', name: 'Boundary %', x: d.map((r) => r.season), y: d.map((r) => r.boundary_pct), line: { color: COLORS.inn1 } },
      { type: 'scatter', mode: 'lines', stackgroup: 'one', name: 'Dot %', x: d.map((r) => r.season), y: d.map((r) => r.dot_pct), line: { color: COLORS.inn2 } },
    ]
    layout = { xaxis: axis('Season'), yaxis: axis('Share (%)') }
  } else if (chart.id === 'batter_pareto') {
    const rows = (d.top_runs || []).slice(0, 15)
    const total = rows.reduce((a, r) => a + r.runs, 0) || 1
    let cum = 0
    const cumPct = rows.map((r) => { cum += r.runs; return (cum / total) * 100 })
    data = [
      { type: 'bar', name: 'Runs', x: rows.map((r) => r.batter), y: rows.map((r) => r.runs), marker: { color: COLORS.inn1 } },
      { type: 'scatter', mode: 'lines+markers', name: 'Cumulative %', yaxis: 'y2', x: rows.map((r) => r.batter), y: cumPct, line: { color: COLORS.bad } },
    ]
    layout = { xaxis: { tickangle: -35 }, yaxis: axis('Runs'), yaxis2: { title: { text: 'Cumulative %' }, overlaying: 'y', side: 'right', range: [0, 105] } }
  } else if (chart.id === 'wicket_pareto') {
    const entries = Object.entries(d.wicket_types || {}).sort((a, b) => b[1] - a[1])
    const total = entries.reduce((a, [, v]) => a + v, 0) || 1
    let cum = 0
    const cumPct = entries.map(([, v]) => { cum += v; return (cum / total) * 100 })
    data = [
      { type: 'bar', name: 'Wickets', x: entries.map(([k]) => k), y: entries.map(([, v]) => v), marker: { color: COLORS.inn2 } },
      { type: 'scatter', mode: 'lines+markers', name: 'Cumulative %', yaxis: 'y2', x: entries.map(([k]) => k), y: cumPct, line: { color: COLORS.bad } },
    ]
    layout = { xaxis: { tickangle: -25 }, yaxis: axis('Wickets'), yaxis2: { title: { text: 'Cumulative %' }, overlaying: 'y', side: 'right', range: [0, 105] } }
  } else if (chart.id === 'team_hbar') {
    const rows = (d.top_teams || []).slice(0, 12)
    data = [{ type: 'bar', orientation: 'h', x: rows.map((r) => r.matches).reverse(), y: rows.map((r) => r.team).reverse(), marker: { color: COLORS.inn1 } }]
    layout = { margin: { l: 160 }, xaxis: axis('Matches') }
  } else if (chart.id === 'batter_hbar') {
    const rows = (d.top_runs || []).slice(0, 15)
    data = [{ type: 'bar', orientation: 'h', x: rows.map((r) => r.runs).reverse(), y: rows.map((r) => r.batter).reverse(), marker: { color: COLORS.accent } }]
    layout = { margin: { l: 150 }, xaxis: axis('Runs') }
  } else if (chart.id === 'innings_box') {
    data = innList.map((k) => ({ type: 'box', y: d.score_boxplot[k], name: `Innings ${k}`, marker: { color: k === 1 ? COLORS.inn1 : COLORS.inn2 } }))
    layout = { yaxis: axis('Runs') }
  } else if (chart.id === 'bowler_box') {
    const rows = (d.best_economy || []).slice(0, 30)
    data = [{ type: 'box', y: rows.map((r) => r.economy), name: 'Top 30 bowlers (economy)', marker: { color: COLORS.good } }]
    layout = { yaxis: axis('Economy rate') }
  }

  return (
    <>
      {summary.length > 0 && <Metrics>{summary.map((s) => <Metric key={s.label} label={s.label} value={s.value} />)}</Metrics>}
      <Card title={`${chart.label} (${fmt.toUpperCase()})`} note="Hover for interactive tooltips; use the top-right camera icon to export PNG.">
        <Chart data={data} layout={layout} height={440} />
      </Card>
    </>
  )
}
