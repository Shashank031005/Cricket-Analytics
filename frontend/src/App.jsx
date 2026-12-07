import { useEffect, useState } from 'react'
import ThemeContext from './contexts/ThemeContext.jsx'
import Overview from './pages/Overview.jsx'
import Analytics from './pages/Analytics.jsx'
import Comparison from './pages/Comparison.jsx'
import PredictionStudio from './pages/PredictionStudio.jsx'
import ChaseSuccess from './pages/ChaseSuccess.jsx'
import AlgorithmLab from './pages/AlgorithmLab.jsx'
import Visualization from './pages/Visualization.jsx'
import Methodology from './pages/Methodology.jsx'

const PAGES = [
  { id: 'overview', label: 'Overview', icon: 'OV', group: 'Dashboard', Component: Overview },
  { id: 'analytics', label: 'Analytics', icon: 'AN', group: 'Explore', Component: Analytics },
  { id: 'visualization', label: 'Visualizations', icon: 'VZ', group: 'Explore', Component: Visualization },
  { id: 'comparison', label: 'Comparison Studio', icon: 'VS', group: 'Explore', Component: Comparison },
  { id: 'prediction', label: 'Prediction Studio', icon: 'AI', group: 'Tools', Component: PredictionStudio },
  { id: 'chase', label: 'Chase Success', icon: 'CS', group: 'Tools', Component: ChaseSuccess },
  { id: 'lab', label: 'Algorithm Lab', icon: 'AL', group: 'Tools', Component: AlgorithmLab },
  { id: 'methodology', label: 'Data & Methodology', icon: 'DM', group: 'Reference', Component: Methodology },
]

export default function App() {
  const [page, setPage] = useState(window.location.hash.slice(1) || 'overview')
  const [collapsed, setCollapsed] = useState(false)
  const [theme, setTheme] = useState(() => window.localStorage.getItem('cricket-analytics-theme') || 'light')
  useEffect(() => { window.location.hash = page }, [page])
  useEffect(() => {
    document.documentElement.dataset.theme = theme
    window.localStorage.setItem('cricket-analytics-theme', theme)
  }, [theme])
  const Current = (PAGES.find((p) => p.id === page) || PAGES[0]).Component
  const currentPage = PAGES.find((p) => p.id === page) || PAGES[0]
  const groups = [...new Set(PAGES.map((p) => p.group))]
  return (
    <ThemeContext.Provider value={theme}>
      <div className={`app${collapsed ? ' sidebar-collapsed' : ''}`}>
        <aside className="sidebar">
          <div className="brand-row">
            <div className="brand">Cricket Analytics<small>Match intelligence</small></div>
            <button className="collapse-btn" aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'} aria-expanded={!collapsed} onClick={() => setCollapsed(!collapsed)}>‹</button>
          </div>
          <nav className="nav" aria-label="Main navigation">
            {groups.map((group) => (
              <div className="nav-group" key={group}>
                <div className="nav-group-label">{group}</div>
                <div className="nav-items">
                  {PAGES.filter((p) => p.group === group).map((p) => (
                    <button key={p.id} className={p.id === page ? 'active' : ''} onClick={() => setPage(p.id)} title={collapsed ? p.label : undefined} aria-current={p.id === page ? 'page' : undefined}>
                      <span className="nav-icon" aria-hidden="true">{p.icon}</span>
                      <span className="nav-label">{p.label}</span>
                    </button>
                  ))}
                </div>
              </div>
            ))}
          </nav>
          <div className="sidebar-footer">
            <div className="utility-context">All formats · one view</div>
          </div>
        </aside>
        <main className="main">
          <div className="utility-bar">
            <div className="utility-context">CRICKET ANALYTICS <span aria-hidden="true">/</span> <span className="utility-page">{currentPage.label}</span></div>
            <div className="utility-right">
              <button className="theme-toggle" onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')} aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}>
                <span className="theme-toggle-copy"><span className="theme-symbol" aria-hidden="true">{theme === 'dark' ? '☀' : '◐'}</span><span className="theme-label">{theme === 'dark' ? 'Light mode' : 'Dark mode'}</span></span>
              </button>
            </div>
          </div>
          <Current go={setPage} />
        </main>
      </div>
    </ThemeContext.Provider>
  )
}
