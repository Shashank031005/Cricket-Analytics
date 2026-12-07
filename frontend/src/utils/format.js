export const pct = (v, d = 1) => (v === null || v === undefined ? '-' : `${(v * 100).toFixed(d)}%`)
export const num = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? '-' : Number(v).toFixed(d))
export const COLORS = { inn1: '#2563eb', inn2: '#f97316', good: '#16a34a', bad: '#dc2626', neutral: '#64748b', accent: '#7c3aed' }
export const FORMAT_LABELS = { test: 'Test', odi: 'ODI', odi_wc: 'ODI World Cup', t20i: 'T20I', t20_wc: 'T20 World Cup', ipl: 'IPL' }
