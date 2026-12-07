import { useContext } from 'react'
import Plotly from 'plotly.js-dist-min'
import createPlotlyComponent from 'react-plotly.js/factory'
import ThemeContext from '../contexts/ThemeContext.jsx'

const Plot = createPlotlyComponent(Plotly)

export default function Chart({ data, layout = {}, height = 320 }) {
  const theme = useContext(ThemeContext)
  const chartInk = theme === 'dark' ? '#dce5f0' : '#334155'
  const chartMuted = theme === 'dark' ? '#8291a7' : '#64748b'
  const chartLine = theme === 'dark' ? '#2b394e' : '#e2e8f0'
  const axis = (overrides = {}) => ({
    gridcolor: chartLine,
    zerolinecolor: chartLine,
    tickfont: { color: chartMuted, ...(overrides.tickfont || {}) },
    title: { ...(overrides.title || {}), font: { color: chartMuted, ...((overrides.title || {}).font || {}) } },
    ...overrides,
  })

  return (
    <Plot
      data={data}
      layout={{
        autosize: true,
        margin: { l: 55, r: 20, t: 38, b: 50 },
        font: { family: 'Inter, system-ui, sans-serif', size: 12, color: chartInk },
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        legend: { orientation: 'h', y: -0.25, font: { color: chartMuted } },
        ...layout,
        xaxis: axis(layout.xaxis),
        yaxis: axis(layout.yaxis),
      }}
      style={{ width: '100%', height }}
      useResizeHandler
      config={{ displaylogo: false, responsive: true, toImageButtonOptions: { format: 'png' } }}
    />
  )
}
