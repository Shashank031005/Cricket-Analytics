import { useState } from 'react'
import useApi from '../hooks/useApi.js'
import Chart from '../components/Chart.jsx'
import { Metric, Metrics, Status, Table } from '../components/ui.jsx'
import { bars } from '../charts/helpers.js'
import { COLORS, FORMAT_LABELS, pct } from '../utils/format.js'

const VISUALIZATIONS = [
  { id: 'bar', label: 'Bars' },
  { id: 'line', label: 'Line' },
  { id: 'area', label: 'Area' },
]

function VisualizationSwitch({ value, onChange, label }) {
  return (
    <div className="chart-switcher" role="group" aria-label={`${label} visualization`}>
      {VISUALIZATIONS.map((visualization) => (
        <button key={visualization.id} type="button" aria-pressed={value === visualization.id} onClick={() => onChange(visualization.id)}>
          {visualization.label}
        </button>
      ))}
    </div>
  )
}

function ChartCard({ title, description, visualization, onVisualizationChange, data, layout }) {
  return (
    <section className="card chart-card">
      <div className="card-heading">
        <div className="card-heading-copy">
          <div className="card-kicker">Format comparison</div>
          <h3>{title}</h3>
          {description && <p className="card-note">{description}</p>}
        </div>
        <VisualizationSwitch value={visualization} onChange={onVisualizationChange} label={title} />
      </div>
      <div className="chart-wrap">
        <Chart data={data} layout={layout} height={300} />
      </div>
    </section>
  )
}

function trendTrace(rows, x, y, name, color, visualization) {
  return {
    type: 'scatter',
    mode: 'lines+markers',
    name,
    x: rows.map((row) => row[x]),
    y: rows.map((row) => row[y]),
    line: { color, width: 3, shape: 'spline' },
    marker: { color, size: 7 },
    ...(visualization === 'area' ? { fill: 'tozeroy', fillcolor: `${color}22` } : {}),
  }
}

export default function Overview({ go }) {
  const [runVisualization, setRunVisualization] = useState('bar')
  const [chaseVisualization, setChaseVisualization] = useState('bar')
  const state = useApi('/datasets/overview')

  return (
    <>
      <div className="overview-heading">
        <div className="heading-copy">
          <div className="eyebrow">Match intelligence · Overview</div>
          <h1>Cricket, at a glance.</h1>
          <p className="subtitle">A complete view of the cleaned datasets, format-level scoring, and chase outcomes.</p>
        </div>
        <div className="heading-aside"><strong>One dashboard. Every format.</strong>Explore coverage, scoring, and outcomes.</div>
      </div>
      <Status state={state}>
        {(d) => {
          const datasets = Object.entries(d.datasets)
          const totalMatches = datasets.reduce((total, [, value]) => total + (value.matches || 0), 0)
          const totalDeliveries = datasets.reduce((total, [, value]) => total + (value.deliveries || 0), 0)
          const runRows = d.cross_format_summary || []
          const chaseEntries = Object.entries(d.chase_labels).filter(([format]) => format !== 'test')
          const chaseRows = chaseEntries.map(([format, value]) => ({ format: FORMAT_LABELS[format] || format, rate: value.rate * 100 }))
          const runData = runVisualization === 'bar'
            ? [bars(runRows, 'variant', 'run_rate', 'Runs per over', COLORS.inn1)]
            : [trendTrace(runRows, 'variant', 'run_rate', 'Runs per over', COLORS.inn1, runVisualization)]
          const chaseData = chaseVisualization === 'bar'
            ? [{ type: 'bar', x: chaseRows.map((row) => row.format), y: chaseRows.map((row) => row.rate), name: 'Chase success', marker: { color: COLORS.good } }]
            : [trendTrace(chaseRows, 'format', 'rate', 'Chase success', COLORS.good, chaseVisualization)]
          const coverageRows = datasets.map(([id, value]) => ({
            format: FORMAT_LABELS[id] || id,
            matches: value.matches,
            deliveries: value.deliveries ?? 'Match data only',
            coverage: value.date_min && value.date_max
              ? `${value.date_min} – ${value.date_max}`
              : value.year_range ? `${value.year_range[0]} – ${value.year_range[1]}` : '-',
            teams: value.teams ?? '-',
            batters: value.batters ?? '-',
            bowlers: value.bowlers ?? '-',
            venues: value.venues ?? value.venues_raw ?? '-',
          }))

          return (
            <>
              <Metrics>
                <Metric label="Datasets" value={datasets.length} hint="Across international and domestic formats" />
                <Metric label="Cleaned matches" value={totalMatches.toLocaleString()} hint="After data-quality processing" />
                <Metric label="Deliveries" value={totalDeliveries.toLocaleString()} hint="Ball-by-ball records available" />
                <Metric label="Data-quality checks" value={d.health.checks} hint={`${d.health.pass} pass · ${d.health.warn} warn · ${d.health.fail} fail`} />
              </Metrics>

              <div className="chart-grid">
                <ChartCard
                  title="Run rate by format"
                  description="World Cup matches are separated from ODI and T20I files to avoid double counting."
                  visualization={runVisualization}
                  onVisualizationChange={setRunVisualization}
                  data={runData}
                  layout={{ xaxis: { title: { text: 'Format variant' } }, yaxis: { title: { text: 'Runs per over' }, rangemode: 'tozero' } }}
                />
                <ChartCard
                  title="Chase success rate"
                  description="Share of valid chases won by the team batting second."
                  visualization={chaseVisualization}
                  onVisualizationChange={setChaseVisualization}
                  data={chaseData}
                  layout={{ xaxis: { title: { text: 'Format' } }, yaxis: { title: { text: 'Successful chases (%)' }, range: [0, 100] } }}
                />
              </div>

              <section className="data-section">
                <div className="data-section-header">
                  <div><h2>Dataset coverage</h2><p>Explore the cleaned match and player coverage in each source.</p></div>
                  <span className="badge good">{datasets.length} datasets</span>
                </div>
                <div className="card coverage-card">
                  <div className="card-heading">
                    <div className="card-heading-copy"><h3>Coverage by format</h3></div>
                  </div>
                  <Table rows={coverageRows} columns={['format', 'matches', 'deliveries', 'coverage', 'teams', 'batters', 'bowlers', 'venues']} />
                </div>
              </section>

              <div className="insights-grid">
                <section className="card">
                  <div className="card-kicker">Data notes</div>
                  <h3>What stands out</h3>
                  <ul className="insight-list">
                    <li>The raw ODI file contained women’s matches; name heuristics detected and excluded them. See Data &amp; Methodology for details.</li>
                    <li>{Object.entries(d.overlap).map(([key, value]) => `${value.found} of ${value.children} ${key.replace(' in ', ' matches found in ')}`).join('; ')}.</li>
                    <li>Chasing teams won {pct(d.chase_labels.ipl.rate)} of valid IPL chases and {pct(d.chase_labels.odi_wc.rate)} of ODI World Cup chases in this data.</li>
                  </ul>
                </section>
                <section className="card">
                  <div className="card-kicker">Continue exploring</div>
                  <h3>Go deeper</h3>
                  <div className="quick-links">
                    <button className="quick-link" onClick={() => go('analytics')}><span>Explore format analytics</span><span aria-hidden="true">→</span></button>
                    <button className="quick-link" onClick={() => go('chase')}><span>Analyze chase success</span><span aria-hidden="true">→</span></button>
                    <button className="quick-link" onClick={() => go('lab')}><span>Open the algorithm lab</span><span aria-hidden="true">→</span></button>
                  </div>
                </section>
              </div>
            </>
          )
        }}
      </Status>
    </>
  )
}
