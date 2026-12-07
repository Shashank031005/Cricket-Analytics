import { useState } from 'react'

export function Card({ title, children, note }) {
  return (
    <section className="card">
      {title && <h3>{title}</h3>}
      {children}
      {note && <p className="note">{note}</p>}
    </section>
  )
}

export function Metric({ label, value, hint }) {
  return (
    <div className="metric">
      <div className="metric-value">{value}</div>
      <div className="metric-label">{label}</div>
      {hint && <div className="metric-hint">{hint}</div>}
    </div>
  )
}

export const Metrics = ({ children }) => <div className="metrics">{children}</div>

export function Select({ label, value, onChange, options }) {
  return (
    <label className="field">
      <span>{label}</span>
      <select value={value ?? ''} onChange={(e) => onChange(e.target.value)}>
        {options.map((o) => {
          const v = typeof o === 'object' ? o.value : o
          const l = typeof o === 'object' ? o.label : o
          return <option key={v} value={v}>{l}</option>
        })}
      </select>
    </label>
  )
}

export function NumberField({ label, value, onChange, min, max, step = 1 }) {
  return (
    <label className="field">
      <span>{label}</span>
      <input type="number" value={value ?? ''} min={min} max={max} step={step} onChange={(e) => onChange(e.target.value === '' ? '' : Number(e.target.value))} />
    </label>
  )
}

export function Tabs({ tabs, active, onChange }) {
  return (
    <div className="tabs" role="tablist">
      {tabs.map((t) => {
        const id = typeof t === 'object' ? t.id : t
        const label = typeof t === 'object' ? t.label : t
        return <button key={id} role="tab" className={id === active ? 'tab active' : 'tab'} onClick={() => onChange(id)}>{label}</button>
      })}
    </div>
  )
}

export function Status({ state, children }) {
  if (state.loading) return <div className="status">Loading...</div>
  if (state.error) return <div className="status error">{state.error.message}</div>
  return children(state.data)
}

export function Table({ rows, columns, maxRows = 50 }) {
  const [sort, setSort] = useState(null)
  if (!rows || rows.length === 0) return <div className="status">No rows.</div>
  const cols = columns || Object.keys(rows[0]).filter((k) => typeof rows[0][k] !== 'object')
  const sorted = sort ? [...rows].sort((a, b) => (a[sort.col] > b[sort.col] ? 1 : -1) * sort.dir) : rows
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>{cols.map((c) => <th key={c} onClick={() => setSort({ col: c, dir: sort && sort.col === c ? -sort.dir : 1 })}>{c.replaceAll('_', ' ')}</th>)}</tr>
        </thead>
        <tbody>
          {sorted.slice(0, maxRows).map((r, i) => (
            <tr key={i}>{cols.map((c) => <td key={c}>{typeof r[c] === 'number' ? (Number.isInteger(r[c]) ? r[c] : r[c].toFixed(3)) : String(r[c] ?? '-')}</td>)}</tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export function Grid({ children }) {
  return <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(380px, 1fr))' }}>{children}</div>
}
