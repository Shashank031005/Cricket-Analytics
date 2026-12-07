import { COLORS } from '../utils/format.js'

export const histTrace = (h, name, color) => ({
  type: 'bar', name, x: h.edges.slice(0, -1), y: h.counts, marker: { color, opacity: 0.7 },
  width: h.edges.slice(1).map((e, i) => e - h.edges[i]), offset: 0,
})
export const bars = (rows, x, y, name, color = COLORS.inn1) => {
  const list = rows || []
  return { type: 'bar', name, x: list.map((r) => r[x]), y: list.map((r) => r[y]), marker: { color } }
}
export const line = (rows, x, y, name, color) => {
  const list = rows || []
  return { type: 'scatter', mode: 'lines+markers', name, x: list.map((r) => r[x]), y: list.map((r) => r[y]), line: { color } }
}
export const kv = (obj) => Object.entries(obj || {}).map(([k, v]) => ({ k, v }))
export const axis = (title) => ({ title: { text: title } })
