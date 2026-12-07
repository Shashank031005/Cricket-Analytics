import { useState } from 'react'
import useApi from '../hooks/useApi.js'
import { Card, Select, Status, Table, Tabs } from '../components/ui.jsx'

export default function Methodology() {
  const [tab, setTab] = useState('inventory')
  return (
    <>
      <h1>Data &amp; Methodology</h1>
      <p className="subtitle">Dataset inventory, quality checks, filtering, entity mapping, evaluation procedure and limitations.</p>
      <Tabs tabs={[{ id: 'inventory', label: 'Dataset inventory' }, { id: 'quality', label: 'Data quality' }, { id: 'mapping', label: 'Entity mapping' }, { id: 'method', label: 'Evaluation and limitations' }, { id: 'bins', label: 'Binning rules' }, { id: 'experiments', label: 'Experiments' }]} active={tab} onChange={setTab} />
      {tab === 'inventory' && <Inventory />}
      {tab === 'quality' && <Quality />}
      {tab === 'mapping' && <Mapping />}
      {(tab === 'method' || tab === 'bins') && <Method bins={tab === 'bins'} />}
      {tab === 'experiments' && <Experiments />}
    </>
  )
}

function Inventory() {
  const state = useApi('/datasets')
  return <Status state={state}>{(d) => d.map((x) => (
    <Card key={x.dataset_id} title={`${x.name} (${x.dataset_id})`} note={x.notes}>
      <p>{x.competition} - {x.cricket_format} - {x.granularity}. Coverage: {x.date_coverage}. Gender scope: {x.gender_scope}.</p>
      <Table rows={x.files} columns={['file_key', 'source_file', 'rows', 'columns', 'granularity', 'rows_after_filter', 'row_filter', 'loaded_status']} />
    </Card>
  ))}</Status>
}

function Quality() {
  const state = useApi('/datasets/quality')
  const [status, setStatus] = useState('all')
  return <Status state={state}>{(d) => {
    const rows = d.checks.filter((c) => status === 'all' || c.status === status)
    return (
      <Card title={`${d.checks.length} automated checks`}>
        <div className="toolbar"><Select label="Status" value={status} onChange={setStatus} options={['all', 'pass', 'warn', 'fail']} /></div>
        <Table rows={rows} columns={['dataset', 'check', 'status', 'failing', 'total', 'note']} maxRows={200} />
      </Card>
    )
  }}</Status>
}

function Mapping() {
  const state = useApi('/datasets/mappings')
  return <Status state={state}>{(d) => (
    <>
      <Card title="Venue mapping status by dataset" note="'matched' mappings are used in analysis; 'probable' and 'review' are kept out until reviewed."><Table rows={Object.entries(d.venue_mapping).map(([k, v]) => ({ dataset: k, ...v }))} /></Card>
      <Card title="Venue attribute validation (venue master)" note="Placeholder coordinates and templated values are not used."><Table rows={[d.venue_attribute_validation]} /></Card>
      <Card title="Player mapping by dataset"><Table rows={Object.entries(d.player_mapping).map(([k, v]) => ({ dataset: k, ...v }))} /></Card>
      <Card title="Men-only rows written (IPL and T20 World Cup)"><Table rows={Object.entries(d.men_only_rows_written).map(([k, v]) => ({ table: k, rows: v }))} /></Card>
    </>
  )}</Status>
}

function Method({ bins }) {
  const state = useApi('/datasets/methodology')
  return <Status state={state}>{(d) => (bins ? (
    <Card title="Discretisation rules for transaction mining" note="Quantile rules are computed on the data in each set; fixed rules are domain thresholds.">
      <Table rows={Object.entries(d.binning_rules).map(([k, v]) => ({ variable: k, type: v.type, cuts: v.cuts.join(', '), labels: v.labels.join(' / ') }))} maxRows={100} />
    </Card>
  ) : (
    <>
      <Card title="Evaluation procedure"><ul>{d.evaluation.map((e) => <li key={e}>{e}</li>)}</ul></Card>
      <Card title="Limitations"><ul>{d.limitations.map((e) => <li key={e}>{e}</li>)}</ul></Card>
    </>
  ))}</Status>
}

function Experiments() {
  const state = useApi('/experiments')
  return <Status state={state}>{(d) => <Card title="Saved experiment results"><Table rows={d} maxRows={200} /></Card>}</Status>
}
