import { useEffect, useState } from 'react'
import useApi from '../hooks/useApi.js'
import { post } from '../services/api.js'
import Chart from '../components/Chart.jsx'
import { Card, Grid, Metric, Metrics, NumberField, Select, Status, Table } from '../components/ui.jsx'
import { COLORS, pct } from '../utils/format.js'

const TASK_LABEL = { first_innings_total: 'First-innings total from an early-innings state', test_draw: 'Test match: draw vs decisive result (after both first innings)', batter_30plus: 'Batter scores 30+ in an innings (from prior form)' }

export default function PredictionStudio() {
  const state = useApi('/prediction/catalogue')
  return (
    <>
      <h1>Prediction Studio</h1>
      <p className="subtitle">General prediction tasks with trained and validated models. Chase probability lives in its own tab.</p>
      <Status state={state}>{(cat) => <Studio cat={cat} />}</Status>
    </>
  )
}

function Studio({ cat }) {
  const tasks = Object.keys(cat)
  const [task, setTask] = useState(tasks[0])
  const entries = Object.entries(cat[task].datasets).flatMap(([ds, ms]) => ms.map((m) => ({ ds, ...m, id: m.checkpoint_over ? `${ds}_over${m.checkpoint_over}` : ds })))
  const ids = [...new Set(entries.map((e) => e.id))]
  const [dataset, setDataset] = useState(ids[0])
  const models = entries.filter((e) => e.id === dataset)
  const [model, setModel] = useState(models[0]?.model)
  const [inputs, setInputs] = useState({})
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  useEffect(() => { const i = Object.keys(cat[task].datasets).flatMap((ds) => cat[task].datasets[ds].map((m) => (m.checkpoint_over ? `${ds}_over${m.checkpoint_over}` : ds))); setDataset(i[0]); setInputs({}); setResult(null) }, [task])
  useEffect(() => { setModel(models[0]?.model); setResult(null) }, [dataset, task])
  const fields = cat[task].fields
  const run = () => { setError(null); post('/prediction/predict', { task, dataset, model, inputs }).then(setResult).catch((e) => { setResult(null); setError(e.message) }) }
  const chosen = models.find((m) => m.model === model)
  return (
    <>
      <div className="toolbar">
        <Select label="Task" value={task} onChange={setTask} options={tasks.map((t) => ({ value: t, label: TASK_LABEL[t] || t }))} />
        <Select label="Dataset / checkpoint" value={dataset} onChange={setDataset} options={ids} />
        <Select label="Model" value={model} onChange={setModel} options={models.map((m) => m.model)} />
      </div>
      {chosen && <Card title="Validated performance of this model (held-out chronological test set)"><Table rows={[chosen.metrics]} /></Card>}
      <Card title="Inputs" note="Optional fields default to training medians when left empty.">
        <div className="toolbar">
          {[...fields.inputs, ...fields.optional].map(([name, label, lo, hi]) => <NumberField key={name} label={`${label}${fields.inputs.some((f) => f[0] === name) ? ' *' : ''}`} min={lo} max={hi} step={hi <= 1 ? 0.01 : 1} value={inputs[name]} onChange={(v) => setInputs({ ...inputs, [name]: v })} />)}
          <button className="btn" onClick={run}>Predict</button>
        </div>
        {error && <div className="status error">{error}</div>}
      </Card>
      {result && (
        <>
          <Metrics>
            {result.prediction !== undefined ? <Metric label="Predicted total" value={`${result.prediction} runs`} hint={`rough range ${result.interval_hint[0]} - ${result.interval_hint[1]}`} /> : <Metric label="Probability" value={pct(result.probability)} />}
            <Metric label="Model" value={result.model} /><Metric label="Training rows" value={result.trained_rows.toLocaleString()} />
          </Metrics>
          <Card title="Explanation"><p>{result.explanation}</p>{result.defaulted_features.length > 0 && <p className="note">Defaulted to training medians: {result.defaulted_features.join(', ')}</p>}</Card>
          <Grid>
            {result.importance && <Card title="Model feature weights / importance"><Chart height={260} data={[{ type: 'bar', orientation: 'h', y: Object.keys(result.importance), x: Object.values(result.importance), marker: { color: COLORS.accent } }]} layout={{ margin: { l: 130 } }} /></Card>}
            {result.calibration && <Card title="Calibration on test data"><Chart height={260} data={[{ type: 'scatter', mode: 'lines+markers', x: result.calibration.map((c) => c.mean_pred), y: result.calibration.map((c) => c.observed), name: 'Model' }, { type: 'scatter', mode: 'lines', x: [0, 1], y: [0, 1], name: 'Perfect', line: { dash: 'dot' } }]} layout={{ xaxis: { title: { text: 'Predicted' } }, yaxis: { title: { text: 'Observed' } } }} /></Card>}
          </Grid>
          <Card title="Limitations"><ul>{result.limitations.map((l) => <li key={l}>{l}</li>)}</ul></Card>
        </>
      )}
    </>
  )
}
