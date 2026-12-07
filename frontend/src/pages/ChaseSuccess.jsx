import { useEffect, useState } from 'react'
import useApi from '../hooks/useApi.js'
import { get, post } from '../services/api.js'
import Chart from '../components/Chart.jsx'
import { Card, Grid, Metric, Metrics, NumberField, Select, Status, Table, Tabs } from '../components/ui.jsx'
import { axis, bars, line } from '../charts/helpers.js'
import { COLORS, pct } from '../utils/format.js'

const TABS = [{ id: 'overview', label: 'Overview' }, { id: 'stats', label: 'Statistical Analysis' }, { id: 'situation', label: 'Situation Analysis' }, { id: 'models', label: 'Model Comparison' }, { id: 'predict', label: 'Prediction' }, { id: 'impact', label: 'Feature Impact' }, { id: 'examples', label: 'Historical Examples' }]
const T20 = ['ipl', 't20i', 't20_wc']

export default function ChaseSuccess() {
  const formats = useApi('/chase/formats')
  const [fmt, setFmt] = useState('ipl')
  const [tab, setTab] = useState('overview')
  return (
    <>
      <h1>Chase Success</h1>
      <p className="subtitle">Given the state of a second innings, how likely is the chasing team to reach the target? Test cricket is excluded; each format is analysed and modelled separately.</p>
      <Status state={formats}>{(f) => <div className="toolbar"><Select label="Format" value={fmt} onChange={setFmt} options={f.map((x) => ({ value: x.id, label: x.label }))} /></div>}</Status>
      <Tabs tabs={TABS} active={tab} onChange={setTab} />
      {tab === 'overview' && <Overview fmt={fmt} />}
      {tab === 'stats' && <Stats fmt={fmt} />}
      {tab === 'situation' && <Situation fmt={fmt} />}
      {tab === 'models' && <Models fmt={fmt} />}
      {tab === 'predict' && <Predict fmt={fmt} />}
      {tab === 'impact' && <Impact fmt={fmt} />}
      {tab === 'examples' && <Examples fmt={fmt} />}
    </>
  )
}

const rateLine = (rows, x, name = 'Success rate') => line(rows, x, 'rate', name, COLORS.good)
const rateLayout = (title) => ({ xaxis: axis(title), yaxis: { title: { text: 'Chase success rate' }, range: [0, 1] } })

function Overview({ fmt }) {
  const s = useApi(`/chase/${fmt}/stats`)
  return <Status state={s}>{(d) => (
    <>
      <Metrics>
        <Metric label="Valid chases" value={d.chases} hint="reduced-over and quarantined matches excluded" /><Metric label="Successful" value={d.successful} /><Metric label="Failed" value={d.failed} />
        <Metric label="Chase success rate" value={pct(d.success_rate)} /><Metric label="Ball states" value={d.states_total.toLocaleString()} hint={`${d.over_end_states.toLocaleString()} at over ends`} />
      </Metrics>
      <Grid>
        <Card title="Target distribution by outcome"><Chart data={[{ type: 'bar', name: 'Successful', x: d.target_hist.edges, y: d.target_hist.success, marker: { color: COLORS.good } }, { type: 'bar', name: 'Failed', x: d.target_hist.edges, y: d.target_hist.failure, marker: { color: COLORS.bad } }]} layout={{ barmode: 'stack', xaxis: axis('Target (bin start)'), yaxis: axis('Chases') }} /></Card>
        <Card title="Success rate by target"><Chart data={[rateLine(d.by_target, 'tbin')]} layout={rateLayout('Target (bin start)')} /></Card>
        <Card title="Success by required rate at over ends"><Chart data={[bars(d.by_rrr, 'rrr', 'rate', 'Success', COLORS.good)]} layout={rateLayout('Required rate band')} /></Card>
        <Card title="Success by wickets remaining"><Chart data={[rateLine(d.by_wickets_remaining, 'wickets_remaining')]} layout={rateLayout('Wickets remaining')} /></Card>
      </Grid>
    </>
  )}</Status>
}

function Heat({ rows, x, y, title }) {
  const xs = [...new Set(rows.map((r) => r[x]))]
  const ys = [...new Set(rows.map((r) => r[y]))]
  const z = ys.map((yy) => xs.map((xx) => rows.find((r) => r[x] === xx && r[y] === yy)?.rate ?? null))
  const text = ys.map((yy) => xs.map((xx) => { const r = rows.find((q) => q[x] === xx && q[y] === yy); return r ? `${(r.rate * 100).toFixed(0)}% (n=${r.n})` : '' }))
  return <Chart data={[{ type: 'heatmap', x: xs, y: ys, z, text, texttemplate: '%{text}', colorscale: 'RdYlGn', zmin: 0, zmax: 1 }]} layout={{ xaxis: axis(x.replaceAll('_', ' ')), yaxis: axis(y.replaceAll('_', ' ')), title: { text: title } }} />
}

function Stats({ fmt }) {
  const s = useApi(`/chase/${fmt}/stats`)
  return <Status state={s}>{(d) => (
    <>
      <Grid>
        <Card title="Success by balls remaining"><Chart data={[bars(d.by_balls_remaining, 'balls_remaining', 'rate', 'Success', COLORS.good)]} layout={rateLayout('Balls remaining (band)')} /></Card>
        <Card title="Success by current run rate"><Chart data={[bars(d.by_crr, 'crr', 'rate', 'Success', COLORS.good)]} layout={rateLayout('Current run rate (band)')} /></Card>
        <Card title="Success by innings phase"><Chart data={[bars(d.by_phase, 'phase', 'rate', 'Success', COLORS.good)]} layout={rateLayout('Phase')} /></Card>
        <Card title="Success by season"><Chart data={[rateLine(d.by_season, 'season')]} layout={rateLayout('Season')} /></Card>
        <Card title="Required rate x wickets remaining"><Heat rows={d.heatmap_rrr_wickets} x="wickets_remaining" y="rrr" title="" /></Card>
        <Card title="Target x innings progress"><Heat rows={d.heatmap_target_progress} x="progress_band" y="target_band" title="" /></Card>
      </Grid>
      <Card title="Success against required rate at each checkpoint"><Chart data={Object.entries(d.rrr_curve_by_checkpoint).map(([k, rows]) => rateLine(rows, 'rrr', k))} layout={rateLayout('Required rate band')} /></Card>
      <Card title="Checkpoint summary" note="Share of chases still alive at the checkpoint, and the success rate among them."><Table rows={Object.entries(d.checkpoint_summary).map(([k, v]) => ({ checkpoint: k, balls: v.balls, chases_alive: v.n, alive_share: v.alive_share, success_rate: v.success_rate }))} /></Card>
      <Card title="Feature distributions by outcome (over-end states)">
        <Chart data={['rrr', 'crr', 'wickets_remaining', 'score_progress'].flatMap((f) => [1, 0].map((o) => ({ type: 'bar', name: `${f} (${o ? 'success' : 'failure'})`, x: [f], y: [d.feature_distribution_by_outcome[f][o].median], marker: { color: o ? COLORS.good : COLORS.bad } })))} layout={{ title: { text: 'Median by outcome' }, barmode: 'group' }} />
      </Card>
      <Grid>
        <Card title="Teams (minimum chases)"><Table rows={d.by_team} /></Card>
        <Card title="Venues" note={`${d.by_venue.note}. ${d.by_venue.venues} venues qualify; ${pct(d.by_venue.mapped_chase_share)} of chases have a validated venue mapping.`}><Table rows={d.by_venue.rows} columns={['venue', 'n', 'rate']} /></Card>
      </Grid>
    </>
  )}</Status>
}

function Situation({ fmt }) {
  const t20 = T20.includes(fmt)
  const [form, setForm] = useState({ target: t20 ? 170 : 280, runs_scored: t20 ? 80 : 130, wickets_lost: 3, balls_elapsed: t20 ? 60 : 150 })
  const [res, setRes] = useState(null)
  const [error, setError] = useState(null)
  useEffect(() => { setForm({ target: t20 ? 170 : 280, runs_scored: t20 ? 80 : 130, wickets_lost: 3, balls_elapsed: t20 ? 60 : 150 }); setRes(null) }, [fmt])
  const run = () => { setError(null); post('/chase/situation', { format: fmt, ...form }).then(setRes).catch((e) => { setRes(null); setError(e.message) }) }
  const set = (k) => (v) => setForm({ ...form, [k]: v })
  return (
    <>
      <div className="toolbar">
        <NumberField label="Target" value={form.target} onChange={set('target')} min={1} /><NumberField label="Runs scored" value={form.runs_scored} onChange={set('runs_scored')} min={0} />
        <NumberField label="Wickets lost" value={form.wickets_lost} onChange={set('wickets_lost')} min={0} max={9} /><NumberField label="Balls elapsed" value={form.balls_elapsed} onChange={set('balls_elapsed')} min={1} max={t20 ? 119 : 299} />
        <button className="btn" onClick={run}>Find historical rate</button>
      </div>
      {error && <div className="status error">{error}</div>}
      {res && (
        <>
          <Metrics>
            <Metric label="Required rate" value={res.state.rrr.toFixed(2)} /><Metric label="Current rate" value={res.state.crr.toFixed(2)} /><Metric label="Runs remaining" value={res.state.runs_remaining} />
            <Metric label="Comparable chases" value={res.matched_chases} /><Metric label="Empirical success rate" value={res.empirical_success_rate === null ? 'n/a' : pct(res.empirical_success_rate)} />
          </Metrics>
          <Card title="Context"><p>{res.note}</p><p className="note">Median runs remaining in comparable successful chases: {res.distribution.success_runs_remaining_median ?? '-'}; failed: {res.distribution.failure_runs_remaining_median ?? '-'}.</p></Card>
        </>
      )}
    </>
  )
}

function Models({ fmt }) {
  const c = useApi(`/chase/${fmt}/comparison`)
  const [scope, setScope] = useState('over_end_all')
  const [model, setModel] = useState('logistic_regression')
  return <Status state={c}>{(d) => {
    const r = d[scope] || d.over_end_all
    const names = Object.keys(r.models).filter((m) => !r.models[m].error)
    const m = r.models[model] || r.models[names[0]]
    const rows = names.map((n) => ({ model: n, accuracy: r.models[n]['at_0.5'].accuracy, precision: r.models[n]['at_0.5'].precision, recall: r.models[n]['at_0.5'].recall, f1: r.models[n]['at_0.5'].f1, roc_auc: r.models[n].roc_auc, pr_auc: r.models[n].pr_auc, brier: r.models[n].brier, log_loss: r.models[n].log_loss }))
    const cm = m['at_0.5'].confusion
    return (
      <>
        <div className="toolbar">
          <Select label="Scope" value={scope} onChange={setScope} options={Object.keys(d)} /><Select label="Model for curves" value={model} onChange={setModel} options={names} />
        </div>
        <Metrics><Metric label="Test rows" value={r.split.test} /><Metric label="Test base rate" value={pct(r.class_balance_test.positive_rate)} /><Metric label="Train rows" value={r.split.train} /></Metrics>
        <Card title="Model metrics (chronological, match-grouped test set)" note="Select by log loss and Brier score as well as accuracy. XGBoost, LightGBM and SHAP were unavailable in the build environment."><Table rows={rows} /></Card>
        <Grid>
          <Card title="ROC curves"><Chart data={names.map((n) => ({ type: 'scatter', mode: 'lines', name: n, x: r.models[n].roc_curve.map((p) => p[0]), y: r.models[n].roc_curve.map((p) => p[1]) }))} layout={{ xaxis: axis('False positive rate'), yaxis: axis('True positive rate') }} /></Card>
          <Card title="Precision-recall curves"><Chart data={names.map((n) => ({ type: 'scatter', mode: 'lines', name: n, x: r.models[n].pr_curve.map((p) => p[0]), y: r.models[n].pr_curve.map((p) => p[1]) }))} layout={{ xaxis: axis('Recall'), yaxis: axis('Precision') }} /></Card>
          <Card title={`Calibration: ${model}`}><Chart data={[{ type: 'scatter', mode: 'lines+markers', name: model, x: m.calibration.map((p) => p.mean_pred), y: m.calibration.map((p) => p.observed) }, { type: 'scatter', mode: 'lines', name: 'Perfect', x: [0, 1], y: [0, 1], line: { dash: 'dot' } }]} layout={{ xaxis: axis('Mean predicted'), yaxis: axis('Observed frequency') }} /></Card>
          <Card title={`Confusion matrix: ${model} (threshold 0.5)`}><Chart data={[{ type: 'heatmap', x: ['Pred fail', 'Pred success'], y: ['Actual success', 'Actual fail'], z: [[cm.fn, cm.tp], [cm.tn, cm.fp]], text: [[cm.fn, cm.tp], [cm.tn, cm.fp]], texttemplate: '%{text}', colorscale: 'Blues' }]} /></Card>
        </Grid>
        <Card title="Snapshot-specific results (logistic regression and gradient boosting)">
          <Table rows={Object.entries(d).filter(([k]) => k !== 'over_end_all').flatMap(([k, v]) => ['logistic_regression', 'gradient_boosting'].map((mm) => ({ snapshot: k, model: mm, test_rows: v.split.test, roc_auc: v.models[mm].roc_auc, brier: v.models[mm].brier, log_loss: v.models[mm].log_loss })))} />
        </Card>
      </>
    )
  }}</Status>
}

function Predict({ fmt }) {
  const t20 = T20.includes(fmt)
  const init = { target: t20 ? 170 : 280, runs_scored: t20 ? 85 : 130, wickets_lost: 3, overs: t20 ? 10.0 : 25.0, chasing_team: '', bowling_team: '', venue: '' }
  const [f, setF] = useState(init)
  const [res, setRes] = useState(null)
  const [error, setError] = useState(null)
  useEffect(() => { setF(init); setRes(null); setError(null) }, [fmt])
  const set = (k) => (v) => setF({ ...f, [k]: v })
  const run = () => { setError(null); post('/chase/predict', { format: fmt, target: f.target, runs_scored: f.runs_scored, wickets_lost: f.wickets_lost, overs: f.overs, chasing_team: f.chasing_team || null, bowling_team: f.bowling_team || null, venue: f.venue || null }).then(setRes).catch((e) => { setRes(null); setError(e.message) }) }
  return (
    <>
      <Card title={`Chase predictor (${t20 ? '20' : '50'}-over innings)`} note="Overs use cricket notation, for example 10.3 is ten overs and three balls. Teams and venue are shown for context and are not model inputs.">
        <div className="toolbar">
          <NumberField label="Target" value={f.target} onChange={set('target')} min={1} /><NumberField label="Current score" value={f.runs_scored} onChange={set('runs_scored')} min={0} />
          <NumberField label="Wickets lost" value={f.wickets_lost} onChange={set('wickets_lost')} min={0} max={9} /><NumberField label={`Overs completed (max ${t20 ? 19.5 : 49.5})`} value={f.overs} onChange={set('overs')} min={0.1} max={t20 ? 19.5 : 49.5} step={0.1} />
          <label className="field"><span>Chasing team (optional)</span><input value={f.chasing_team} onChange={(e) => set('chasing_team')(e.target.value)} /></label>
          <label className="field"><span>Bowling team (optional)</span><input value={f.bowling_team} onChange={(e) => set('bowling_team')(e.target.value)} /></label>
          <label className="field"><span>Venue (optional)</span><input value={f.venue} onChange={(e) => set('venue')(e.target.value)} /></label>
          <button className="btn" onClick={run}>Predict</button>
        </div>
        {error && <div className="status error">{error}</div>}
      </Card>
      {res && (
        <>
          <Card title="Estimated outcome">
            <div className="probbar"><div style={{ width: `${res.success_probability * 100}%`, background: COLORS.good }}>{pct(res.success_probability, 0)} chase succeeds</div><div style={{ width: `${res.failure_probability * 100}%`, background: COLORS.bad }}>{pct(res.failure_probability, 0)}</div></div>
            <p className="note">Model: {res.model} ({res.format}). Held-out calibration error {res.calibration.test_ece}, Brier {res.calibration.test_brier}, ROC-AUC {res.calibration.test_roc_auc} on {res.calibration.test_chases} chases. {res.calibration.note}</p>
          </Card>
          <Metrics>
            <Metric label="Current run rate" value={res.situation.current_run_rate} /><Metric label="Required run rate" value={res.situation.required_run_rate} /><Metric label="Runs remaining" value={res.situation.runs_remaining} />
            <Metric label="Balls remaining" value={res.situation.balls_remaining} /><Metric label="Wickets remaining" value={res.situation.wickets_remaining} />
          </Metrics>
          <Grid>
            <Card title="What-if scenarios"><Table rows={res.what_if_scenarios} /></Card>
            <Card title="Global feature importance (drop in ROC-AUC when shuffled)"><Chart height={280} data={[{ type: 'bar', orientation: 'h', y: Object.keys(res.global_feature_importance), x: Object.values(res.global_feature_importance), marker: { color: COLORS.accent } }]} layout={{ margin: { l: 130 } }} /></Card>
          </Grid>
          <Card title="Similar historical situations" note={`Among the 50 closest distinct chases, ${pct(res.similar_states.neighbourhood_success_rate)} succeeded.`}><Table rows={res.similar_states.matches} /></Card>
          <Card title="Caveats"><ul>{res.caveats.map((c) => <li key={c}>{c}</li>)}</ul></Card>
        </>
      )}
    </>
  )
}

function Impact({ fmt }) {
  const s = useApi(`/chase/${fmt}/impact`)
  return <Status state={s}>{(d) => {
    const scopes = Object.keys(d.logistic_regression_standardised_coefficients_by_scope)
    const feats = Object.keys(d.permutation_importance_auc_drop)
    return (
      <>
        <Grid>
          <Card title={`Permutation importance (${d.production_model})`}><Chart data={[{ type: 'bar', orientation: 'h', y: feats, x: feats.map((f) => d.permutation_importance_auc_drop[f]), marker: { color: COLORS.accent } }]} layout={{ margin: { l: 130 } }} height={380} /></Card>
          <Card title="Logistic regression coefficients by snapshot (standardised)"><Chart data={scopes.map((sc) => ({ type: 'bar', name: sc, x: feats, y: feats.map((f) => d.logistic_regression_standardised_coefficients_by_scope[sc][f]) }))} layout={{ barmode: 'group' }} height={380} /></Card>
          <Card title="Decision-tree importance by snapshot"><Chart data={Object.entries(d.decision_tree_importance_by_scope).map(([sc, imp]) => ({ type: 'bar', name: sc, x: feats, y: feats.map((f) => imp[f]) }))} layout={{ barmode: 'group' }} height={380} /></Card>
          <Card title="Random-forest importance by snapshot"><Chart data={Object.entries(d.random_forest_importance_by_scope).map(([sc, imp]) => ({ type: 'bar', name: sc, x: feats, y: feats.map((f) => imp[f]) }))} layout={{ barmode: 'group' }} height={380} /></Card>
        </Grid>
        <Card title="Sensitivity: success probability as runs scored changes" note={d.notes.join(' ')}>
          <Chart data={Object.entries(d.sensitivity_probability_vs_runs_scored).map(([k, rows]) => line(rows, 'runs_scored', 'probability', k))} layout={{ xaxis: axis('Runs scored'), yaxis: { title: { text: 'Success probability' }, range: [0, 1] } }} />
        </Card>
      </>
    )
  }}</Status>
}

function Examples({ fmt }) {
  const [team, setTeam] = useState('')
  const [outcome, setOutcome] = useState('')
  const [pick, setPick] = useState(null)
  const list = useApi(`/chase/${fmt}/examples?${team ? `team=${encodeURIComponent(team)}&` : ''}${outcome ? `outcome=${outcome}` : ''}`)
  const traj = useApi(pick ? `/chase/${fmt}/trajectory/${pick}` : null)
  return (
    <>
      <div className="toolbar"><label className="field"><span>Chasing team contains</span><input value={team} onChange={(e) => setTeam(e.target.value)} /></label><Select label="Outcome" value={outcome} onChange={setOutcome} options={[{ value: '', label: 'All' }, { value: 'success', label: 'Successful' }, { value: 'failure', label: 'Failed' }]} /></div>
      <Status state={list}>{(d) => <Card title="Recent chases (click a row's match id below to see its trajectory)"><Table rows={d.rows} />{d.rows.map((r) => <button key={r.match_id} className="btn secondary" style={{ margin: 3 }} onClick={() => setPick(r.match_id)}>{r.match_id}</button>)}</Card>}</Status>
      {pick && <Status state={traj}>{(t) => (
        <Card title={`Chase trajectory: ${pick}`} note="Model probability after each completed over (the model sees only information up to that point).">
          <Chart data={[line(t, 'balls_elapsed', 'probability', 'Success probability', COLORS.good)]} layout={{ xaxis: axis('Balls elapsed'), yaxis: { title: { text: 'Probability' }, range: [0, 1] } }} />
          <Table rows={t} />
        </Card>
      )}</Status>}
    </>
  )
}
