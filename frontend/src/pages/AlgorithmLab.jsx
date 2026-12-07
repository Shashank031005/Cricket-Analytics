import { useState } from 'react'
import useApi from '../hooks/useApi.js'
import { post } from '../services/api.js'
import Chart from '../components/Chart.jsx'
import { Card, Grid, Metric, Metrics, NumberField, Select, Status, Table, Tabs } from '../components/ui.jsx'
import { axis, line } from '../charts/helpers.js'
import { COLORS, pct } from '../utils/format.js'

const TABS = [{ id: 'spark', label: 'PySpark Mining' }, { id: 'fim', label: 'Frequent Itemsets' }, { id: 'clf', label: 'Classification' }, { id: 'reg', label: 'Regression' }, { id: 'clu', label: 'Clustering' }, { id: 'ga', label: 'Genetic Algorithm' }, { id: 'schema', label: 'Schema Analysis' }, { id: 'lcs', label: 'Learning Classifier Systems' }]

export default function AlgorithmLab() {
  const [tab, setTab] = useState('spark')
  return (
    <>
      <h1>Mining Explorer / Algorithm Lab</h1>
      <p className="subtitle">Every algorithm is implemented in this project and run on the cleaned cricket data. Results shown here are saved experiment outputs; the live-run panels execute the algorithm on demand.</p>
      <Tabs tabs={TABS} active={tab} onChange={setTab} />
      {tab === 'spark' && <SparkTab />}
      {tab === 'fim' && <Fim />}
      {tab === 'clf' && <Supervised kind="classification" />}
      {tab === 'reg' && <Supervised kind="regression" />}
      {tab === 'clu' && <Clustering />}
      {tab === 'ga' && <Ga />}
      {tab === 'schema' && <Schema />}
      {tab === 'lcs' && <Lcs />}
    </>
  )
}

function Fim() {
  const sets = useApi('/mining/sets')
  const saved = useApi('/mining/results')
  const [cfg, setCfg] = useState({ transaction_set: 'C_chase_ipl', algorithm: 'spark_fpgrowth', min_support: 0.05, min_confidence: 0.6 })
  const [res, setRes] = useState(null)
  const [error, setError] = useState(null)
  const [busy, setBusy] = useState(false)
  const algos = ['spark_fpgrowth', 'apriori', 'fp_growth', 'hash_apriori', 'partition_apriori', 'eclat', 'dic', 'aclose', 'pincer_search', 'declat']
  const run = () => { setBusy(true); setError(null); post('/mining/run', cfg).then(setRes).catch((e) => { setRes(null); setError(e.message) }).finally(() => setBusy(false)) }
  return (
    <>
      <Card title="Run an algorithm" note="A: innings profile, B: batter profile, C: chase state, D: bowling phase. Large sets are sampled to 30,000 transactions for live runs.">
        <div className="toolbar">
          <Status state={sets}>{(s) => <Select label="Transaction set" value={cfg.transaction_set} onChange={(v) => setCfg({ ...cfg, transaction_set: v })} options={s} />}</Status>
          <Select label="Algorithm" value={cfg.algorithm} onChange={(v) => setCfg({ ...cfg, algorithm: v })} options={algos} />
          <NumberField label="Min support" value={cfg.min_support} onChange={(v) => setCfg({ ...cfg, min_support: v })} min={0.005} max={0.9} step={0.005} />
          <NumberField label="Min confidence" value={cfg.min_confidence} onChange={(v) => setCfg({ ...cfg, min_confidence: v })} min={0.1} max={1} step={0.05} />
          <button className="btn" onClick={run} disabled={busy}>{busy ? 'Running...' : 'Run'}</button>
        </div>
        {error && <div className="status error">{error}</div>}
      </Card>
      {res && (
        <>
          <Metrics><Metric label="Runtime" value={`${res.runtime_seconds}s`} /><Metric label="Frequent itemsets" value={res.itemsets} /><Metric label="Closed / maximal" value={`${res.closed ?? 'n/a'} / ${res.maximal ?? 'n/a'}`} /><Metric label="Rules" value={res.rules} /><Metric label="Transactions" value={res.transactions_used.toLocaleString()} /></Metrics>
          <Grid>
            <Card title="Top itemsets by support"><Table rows={res.top_itemsets.map((i) => ({ items: i.items.join(' + '), support: i.support, count: i.count }))} /></Card>
            <Card title="Top rules by lift (consequent is the outcome)"><Table rows={res.top_rules.map((r) => ({ antecedent: r.antecedent.join(' + '), consequent: r.consequent.join(), support: r.support, confidence: r.confidence, lift: r.lift, leverage: r.leverage }))} /></Card>
          </Grid>
        </>
      )}
      <Status state={saved}>{(d) => <FimSaved d={d} />}</Status>
    </>
  )
}

function FimSaved({ d }) {
  const [set, setSet] = useState('C_chase_ipl')
  const cmp = d.comparison.filter((r) => r.set === 'C_chase_ipl' && r.min_support === 0.1)
  const sens = d.sensitivity.filter((r) => r.set === set)
  const sc = d.scalability
  const rules = d.rules[set]
  const algos = [...new Set(sc.map((r) => r.algorithm))]
  return (
    <>
      <h2>Saved experiments (seed {d.seed})</h2>
      <p className="note">All {d.comparison.length} algorithm runs produced exactly the same frequent itemsets as Apriori: {String(d.comparison.every((r) => r.correct_vs_apriori))}.</p>
      <Grid>
        <Card title="Runtime on the IPL chase-state set (support 0.10)"><Chart data={[{ type: 'bar', x: cmp.map((r) => r.algorithm), y: cmp.map((r) => r.seconds), marker: { color: COLORS.inn1 } }]} layout={{ yaxis: axis('Seconds') }} /></Card>
        <Card title="Peak memory (tracemalloc, MB)"><Chart data={[{ type: 'bar', x: d.memory.map((r) => r.algorithm), y: d.memory.map((r) => r.peak_mb), marker: { color: COLORS.accent } }]} layout={{ yaxis: axis('MB') }} /></Card>
        <Card title="Scalability (ODI chase states, support 0.05)"><Chart data={algos.map((a) => ({ type: 'scatter', mode: 'lines+markers', name: a, x: sc.filter((r) => r.algorithm === a).map((r) => r.transactions), y: sc.filter((r) => r.algorithm === a).map((r) => r.seconds) }))} layout={{ xaxis: axis('Transactions'), yaxis: axis('Seconds') }} /></Card>
        <Card title="Candidates generated (support 0.10)"><Table rows={cmp.map((r) => ({ algorithm: r.algorithm, itemsets: r.itemsets, candidates: r.candidates ?? 'n/a', seconds: r.seconds }))} /></Card>
      </Grid>
      <div className="toolbar"><Select label="Transaction set" value={set} onChange={setSet} options={Object.keys(d.rules)} /></div>
      <Grid>
        <Card title="Support vs itemset count"><Chart data={[{ type: 'scatter', mode: 'lines+markers', x: sens.map((r) => r.min_support), y: sens.map((r) => r.itemsets) }]} layout={{ xaxis: { ...axis('Minimum support'), type: 'log' }, yaxis: { ...axis('Frequent itemsets'), type: 'log' } }} /></Card>
        <Card title="Rule confidence vs lift"><Chart data={[{ type: 'scatter', mode: 'markers', x: rules.scatter.map((p) => p[0]), y: rules.scatter.map((p) => p[1]), marker: { color: rules.scatter.map((p) => p[2]), colorscale: 'Viridis', colorbar: { title: 'support' }, opacity: 0.7 } }]} layout={{ xaxis: axis('Confidence'), yaxis: axis('Lift') }} /></Card>
      </Grid>
      <Metrics><Metric label="Frequent itemsets" value={rules.frequent_itemsets} /><Metric label="Closed" value={rules.closed} /><Metric label="Maximal" value={rules.maximal} /><Metric label="Rules (conf >= 0.5)" value={rules.rules} /><Metric label="Strong (conf>=0.8, lift>=1.2)" value={rules.strong_rules} /><Metric label="Non-redundant" value={rules.non_redundant} /></Metrics>
      <Card title="Highest-lift non-redundant rules (support >= 3%)"><Table rows={rules.top_by_lift.map((r) => ({ antecedent: r.antecedent.join(' + '), consequent: r.consequent.join(), support: r.support, confidence: r.confidence, lift: r.lift }))} /></Card>
    </>
  )
}

function Supervised({ kind }) {
  const list = useApi(`/${kind}`)
  const [task, setTask] = useState(null)
  return <Status state={list}>{(names) => <SupervisedTask kind={kind} names={names} task={task || names[0]} setTask={setTask} />}</Status>
}

function SupervisedTask({ kind, names, task, setTask }) {
  const r = useApi(`/${kind}/${task}`)
  const [model, setModel] = useState(null)
  return (
    <>
      <div className="toolbar"><Select label="Task" value={task} onChange={(v) => { setTask(v); setModel(null) }} options={names} /></div>
      <Status state={r}>{(d) => (kind === 'classification' ? <Clf d={d} model={model} setModel={setModel} /> : <Reg d={d} model={model} setModel={setModel} />)}</Status>
    </>
  )
}

function Clf({ d, model, setModel }) {
  const names = Object.keys(d.models).filter((m) => !d.models[m].error)
  const sel = model && d.models[model] ? model : names.find((n) => n === 'gradient_boosting') || names[0]
  const m = d.models[sel]
  const cm = m['at_0.5'].confusion
  const rows = names.map((n) => ({ model: n, accuracy: d.models[n]['at_0.5'].accuracy, precision: d.models[n]['at_0.5'].precision, recall: d.models[n]['at_0.5'].recall, f1: d.models[n]['at_0.5'].f1, f1_tuned: d.models[n].tuned?.f1, roc_auc: d.models[n].roc_auc, pr_auc: d.models[n].pr_auc, brier: d.models[n].brier, log_loss: d.models[n].log_loss, seconds: d.models[n].fit_predict_seconds }))
  return (
    <>
      <Metrics><Metric label="Rows" value={d.rows.toLocaleString()} /><Metric label="Test rows" value={d.split.test.toLocaleString()} /><Metric label="Positive rate (test)" value={pct(d.class_balance_test.positive_rate)} /><Metric label="Majority-class accuracy" value={pct(d.class_balance_test.majority_accuracy)} /></Metrics>
      <Card title="Model comparison" note={`Chronological split by match. f1_tuned uses a threshold chosen on a validation block. Unavailable: ${Object.keys(d.unavailable_models).join(', ')}.`}><Table rows={rows} /></Card>
      <div className="toolbar"><Select label="Model for plots" value={sel} onChange={setModel} options={names} /></div>
      <Grid>
        <Card title="ROC curves"><Chart data={names.map((n) => ({ type: 'scatter', mode: 'lines', name: n, x: d.models[n].roc_curve.map((p) => p[0]), y: d.models[n].roc_curve.map((p) => p[1]) }))} layout={{ xaxis: axis('False positive rate'), yaxis: axis('True positive rate') }} /></Card>
        <Card title="Precision-recall curves"><Chart data={names.map((n) => ({ type: 'scatter', mode: 'lines', name: n, x: d.models[n].pr_curve.map((p) => p[0]), y: d.models[n].pr_curve.map((p) => p[1]) }))} layout={{ xaxis: axis('Recall'), yaxis: axis('Precision') }} /></Card>
        <Card title={`Confusion matrix: ${sel}`}><Chart data={[{ type: 'heatmap', x: ['Pred 0', 'Pred 1'], y: ['Actual 1', 'Actual 0'], z: [[cm.fn, cm.tp], [cm.tn, cm.fp]], text: [[cm.fn, cm.tp], [cm.tn, cm.fp]], texttemplate: '%{text}', colorscale: 'Blues' }]} /></Card>
        <Card title={`Calibration: ${sel}`}><Chart data={[{ type: 'scatter', mode: 'lines+markers', x: m.calibration.map((p) => p.mean_pred), y: m.calibration.map((p) => p.observed), name: sel }, { type: 'scatter', mode: 'lines', x: [0, 1], y: [0, 1], name: 'Perfect', line: { dash: 'dot' } }]} layout={{ xaxis: axis('Predicted'), yaxis: axis('Observed') }} /></Card>
        {m.importance && <Card title={`Feature importance / coefficients: ${sel}`}><Chart data={[{ type: 'bar', orientation: 'h', y: Object.keys(m.importance), x: Object.values(m.importance), marker: { color: COLORS.accent } }]} layout={{ margin: { l: 150 } }} /></Card>}
        {d.models.decision_tree_gini?.tree_text && <Card title="Decision tree (gini), first three levels"><pre className="trace">{d.models.decision_tree_gini.tree_text}</pre></Card>}
      </Grid>
    </>
  )
}

function Reg({ d, model, setModel }) {
  const names = Object.keys(d.models)
  const sel = model && d.models[model] ? model : names[names.length - 1]
  const m = d.models[sel]
  return (
    <>
      <Metrics><Metric label="Rows" value={d.rows} /><Metric label="Test rows" value={d.split.test} /><Metric label="Target mean (test)" value={d.target_summary_test.mean} /><Metric label="Target std (test)" value={d.target_summary_test.std} /></Metrics>
      <Card title="Model comparison"><Table rows={names.map((n) => ({ model: n, mae: d.models[n].mae, rmse: d.models[n].rmse, mse: d.models[n].mse, r2: d.models[n].r2, q1_mae: d.models[n].mae_by_score_quartile[0], q4_mae: d.models[n].mae_by_score_quartile[3] }))} /></Card>
      <div className="toolbar"><Select label="Model for plots" value={sel} onChange={setModel} options={names} /></div>
      <Grid>
        <Card title="Actual vs predicted"><Chart data={[{ type: 'scatter', mode: 'markers', x: m.actual_vs_predicted.map((p) => p[0]), y: m.actual_vs_predicted.map((p) => p[1]), marker: { color: COLORS.inn1, opacity: 0.5 } }, { type: 'scatter', mode: 'lines', x: [Math.min(...m.actual_vs_predicted.map((p) => p[0])), Math.max(...m.actual_vs_predicted.map((p) => p[0]))], y: [Math.min(...m.actual_vs_predicted.map((p) => p[0])), Math.max(...m.actual_vs_predicted.map((p) => p[0]))], line: { dash: 'dot' }, name: 'Perfect' }]} layout={{ xaxis: axis('Actual'), yaxis: axis('Predicted') }} /></Card>
        <Card title="Residual distribution"><Chart data={[{ type: 'bar', x: m.residual_edges.slice(0, -1), y: m.residual_hist, marker: { color: COLORS.inn2 } }]} layout={{ xaxis: axis('Residual (actual - predicted)'), yaxis: axis('Count') }} /></Card>
        <Card title="Error by score quartile (MAE)"><Chart data={[{ type: 'bar', x: ['Q1 (lowest)', 'Q2', 'Q3', 'Q4 (highest)'], y: m.mae_by_score_quartile, marker: { color: COLORS.bad } }]} /></Card>
        {m.importance && <Card title="Feature importance / coefficients"><Chart data={[{ type: 'bar', orientation: 'h', y: Object.keys(m.importance), x: Object.values(m.importance), marker: { color: COLORS.accent } }]} layout={{ margin: { l: 150 } }} /></Card>}
      </Grid>
    </>
  )
}

const CLU_ENTITIES = ['batters_ipl', 'batters_t20i', 'batters_odi', 'bowlers_ipl', 'bowlers_t20i', 'bowlers_odi', 'teams_ipl_seasons', 'innings_ipl', 'chase_states_ipl']
const CLU_ALGOS = ['kmeans', 'kmedoids', 'hierarchical_ward', 'hierarchical_single', 'hierarchical_complete', 'hierarchical_average', 'hierarchical_centroid', 'divisive', 'dbscan', 'grid_based', 'gmm_em']

function Clustering() {
  const [entity, setEntity] = useState('batters_ipl')
  const r = useApi(`/clustering/${entity}`)
  const [live, setLive] = useState({ algorithm: 'kmeans', k: 4 })
  const [liveRes, setLiveRes] = useState(null)
  const [error, setError] = useState(null)
  const run = () => { setError(null); post('/clustering/run', { entity, ...live }).then(setLiveRes).catch((e) => setError(e.message)) }
  return (
    <>
      <div className="toolbar"><Select label="Entity" value={entity} onChange={(v) => { setEntity(v); setLiveRes(null) }} options={CLU_ENTITIES} /></div>
      <Status state={r}>{(d) => <ClusterSaved d={d} />}</Status>
      <Card title="Run a clustering algorithm now">
        <div className="toolbar"><Select label="Algorithm" value={live.algorithm} onChange={(v) => setLive({ ...live, algorithm: v })} options={CLU_ALGOS} /><NumberField label="k (ignored by DBSCAN and grid)" value={live.k} onChange={(v) => setLive({ ...live, k: v })} min={2} max={10} /><button className="btn" onClick={run}>Run</button></div>
        {error && <div className="status error">{error}</div>}
        {liveRes && <><Metrics><Metric label="Clusters" value={liveRes.metrics.clusters} /><Metric label="Silhouette" value={liveRes.metrics.silhouette ?? 'n/a'} /><Metric label="Davies-Bouldin" value={liveRes.metrics.davies_bouldin ?? 'n/a'} /><Metric label="Noise %" value={liveRes.metrics.noise_pct} /></Metrics>
          <Chart data={Object.entries(liveRes.pca.reduce((a, p) => { (a[p[2]] ||= []).push(p); return a }, {})).map(([c, pts]) => ({ type: 'scatter', mode: 'markers', name: `cluster ${c}`, x: pts.map((p) => p[0]), y: pts.map((p) => p[1]), text: pts.map((p) => p[3]) }))} layout={{ xaxis: axis('PC1'), yaxis: axis('PC2') }} />
          <Table rows={liveRes.profiles} /></>}
      </Card>
    </>
  )
}

function ClusterSaved({ d }) {
  const algos = Object.keys(d.algorithms)
  const [algo, setAlgo] = useState('kmeans')
  const selAlgo = d.algorithms[algo] ? algo : algos[0]
  const selStats = d.algorithms[selAlgo]
  const feats = d.features
  const z = d.profiles.z_means
  const dendro = d.dendrogram
  const clusters = Object.keys(d.profiles.sizes)
  return (
    <>
      <Metrics><Metric label="Entities" value={d.rows} /><Metric label="Chosen k" value={d.chosen_k} hint="best silhouette for k in 3..7" /><Metric label="Features" value={feats.length} /></Metrics>
      <div className="toolbar"><Select label="Selected algorithm" value={selAlgo} onChange={setAlgo} options={algos} /></div>
      <Metrics>
        <Metric label="Clusters" value={selStats.clusters} />
        <Metric label="Noise %" value={selStats.noise_pct} />
        <Metric label="Silhouette" value={selStats.silhouette ?? 'n/a'} />
        <Metric label="Davies-Bouldin" value={selStats.davies_bouldin ?? 'n/a'} />
        <Metric label="Calinski-Harabasz" value={selStats.calinski_harabasz ?? 'n/a'} />
        <Metric label="Stability (ARI)" value={selStats.stability_ari ?? 'n/a'} />
      </Metrics>
      <Grid>
        <Card title={`Cluster size distribution: ${selAlgo}`}><Chart data={[{ type: 'bar', x: Object.keys(selStats.sizes).map((c) => `cluster ${c}`), y: Object.values(selStats.sizes), marker: { color: COLORS.inn1 } }]} layout={{ xaxis: axis('Cluster'), yaxis: axis('Entities') }} /></Card>
        <Card title="Choosing k (k-means)"><Chart data={[{ type: 'scatter', mode: 'lines+markers', name: 'Silhouette', x: d.k_selection.map((r) => r.k), y: d.k_selection.map((r) => r.silhouette) }, { type: 'scatter', mode: 'lines+markers', name: 'Davies-Bouldin', x: d.k_selection.map((r) => r.k), y: d.k_selection.map((r) => r.davies_bouldin) }]} layout={{ xaxis: axis('k') }} /></Card>
        <Card title="PCA projection (k-means clusters)" note={`Explained variance: ${d.pca.explained.map((v) => pct(v)).join(', ')}. PCA is for display only.`}><Chart data={clusters.map((c) => { const pts = d.pca.points.filter((p) => String(p[2]) === c); return { type: 'scatter', mode: 'markers', name: `cluster ${c}`, x: pts.map((p) => p[0]), y: pts.map((p) => p[1]), text: pts.map((p) => p[3]) } })} layout={{ xaxis: axis('PC1'), yaxis: axis('PC2') }} height={380} /></Card>
        <Card title="Cluster profiles (z-score of cluster mean)"><Chart data={[{ type: 'heatmap', x: feats, y: z.map((r) => `cluster ${r.cluster}`), z: z.map((r) => feats.map((f) => r[f])), colorscale: 'RdBu', zmid: 0, reversescale: true }]} layout={{ margin: { l: 80, b: 110 } }} height={360} /></Card>
        <Card title="Dendrogram (Ward, 60 sampled entities)"><Chart data={dendro.icoord.map((x, i) => ({ type: 'scatter', mode: 'lines', x: dendro.dcoord[i], y: x, line: { color: COLORS.neutral }, hoverinfo: 'skip', showlegend: false }))} layout={{ xaxis: axis('Distance'), yaxis: { showticklabels: false } }} height={380} /></Card>
      </Grid>
      <Card title="Algorithm comparison" note="High silhouette with tiny clusters usually means single-linkage-style outlier clusters. Check the sizes."><Table rows={Object.entries(d.algorithms).map(([k, v]) => ({ algorithm: k, clusters: v.clusters, noise_pct: v.noise_pct, silhouette: v.silhouette, davies_bouldin: v.davies_bouldin, calinski_harabasz: v.calinski_harabasz, stability_ari: v.stability_ari, smallest_cluster: Math.min(...Object.values(v.sizes)), points: v.points }))} /></Card>
      <Card title="Representative entities per cluster"><Table rows={Object.entries(d.profiles.representatives).map(([c, names]) => ({ cluster: c, size: d.profiles.sizes[c], examples: names.join(', ') }))} /></Card>
    </>
  )
}

function Ga() {
  const r = useApi('/optimization/results')
  const [cfg, setCfg] = useState({ generations: 40, population: 60, crossover: 0.9 })
  const [live, setLive] = useState(null)
  const [error, setError] = useState(null)
  const run = () => { setError(null); post('/optimization/run', cfg).then(setLive).catch((e) => setError(e.message)) }
  return (
    <>
      <Status state={r}>{(d) => {
        const gens = d.ga.curve_best_mean.map((_, i) => i)
        const t = d.trace_generation0
        return (
          <>
            <Card title="Problem definition" note={d.problem.note}><p>{d.problem.description}. Chromosome: {d.problem.chromosome}. Fitness: {d.problem.fitness}.</p><Table rows={[d.problem.weights]} /></Card>
            <Metrics><Metric label="GA best (mean of 30 seeds)" value={d.ga.best_fitness_mean} hint={`std ${d.ga.best_fitness_std}`} /><Metric label="Differential evolution" value={d.differential_evolution.best_fitness_mean} /><Metric label="Random search" value={d.baselines.random_search_same_budget.mean_best} /><Metric label="Greedy top-11" value={d.baselines.greedy_top11_by_bat_plus_bowl.fitness.toFixed(3)} /></Metrics>
            <Grid>
              <Card title="Convergence (mean over 30 seeds)"><Chart data={[line(gens.map((g) => ({ g, v: d.ga.curve_best_mean[g] })), 'g', 'v', 'GA best', COLORS.inn1), line(gens.map((g) => ({ g, v: d.ga.curve_mean_fitness[g] })), 'g', 'v', 'GA mean', COLORS.inn2)]} layout={{ xaxis: axis('Generation'), yaxis: axis('Fitness') }} /></Card>
              <Card title="Population diversity"><Chart data={[line(gens.map((g) => ({ g, v: d.ga.diversity[g] })), 'g', 'v', 'Diversity', COLORS.accent)]} layout={{ xaxis: axis('Generation'), yaxis: axis('Mean gene variance (x2)') }} /></Card>
              <Card title="GA vs differential evolution (best fitness)"><Chart data={[line(gens.map((g) => ({ g, v: d.ga.curve_best_mean[g] })), 'g', 'v', 'GA (60 per generation)', COLORS.inn1), { type: 'scatter', mode: 'lines', name: 'DE (40 per generation)', x: d.differential_evolution.curve_best_mean.map((_, i) => i * 40 / 60), y: d.differential_evolution.curve_best_mean, line: { color: COLORS.good } }]} layout={{ xaxis: axis('Generation-equivalent (equal evaluations)'), yaxis: axis('Fitness') }} /></Card>
              <Card title="Best XI found"><p>{d.ga.best_xi.join(', ')}</p><p className="note">DE best XI: {d.differential_evolution.best_xi.join(', ')}</p></Card>
            </Grid>
            <Card title="Generation 0 execution trace" note={`Population ${t.population_size}, crossover rate ${t.crossover_rate}, mutation rate ${t.mutation_rate.toFixed(4)}, ${t.bit_flips} bit flips.`}>
              <Table rows={t.fitness.slice(0, 10).map((f, i) => ({ chromosome: i, fitness: f, selected_as_parent_count: t.parents.filter((p) => p === i).length, bits: t.population[i].join('') }))} />
              <p className="note">Single-point crossovers (parent a, parent b, cut): {t.crossover_points.slice(0, 6).map((c) => `(${c.join(',')})`).join(' ')}</p>
            </Card>
          </>
        )
      }}</Status>
      <Card title="Run the genetic algorithm now">
        <div className="toolbar"><NumberField label="Generations" value={cfg.generations} onChange={(v) => setCfg({ ...cfg, generations: v })} min={5} max={150} /><NumberField label="Population" value={cfg.population} onChange={(v) => setCfg({ ...cfg, population: v })} min={10} max={200} /><NumberField label="Crossover rate" value={cfg.crossover} onChange={(v) => setCfg({ ...cfg, crossover: v })} min={0} max={1} step={0.05} /><button className="btn" onClick={run}>Run</button></div>
        {error && <div className="status error">{error}</div>}
        {live && <><Chart data={[line(live.history, 'generation', 'best', 'Best', COLORS.inn1), line(live.history, 'generation', 'mean', 'Mean', COLORS.inn2)]} layout={{ xaxis: axis('Generation') }} /><p>Best fitness {live.best_fitness.toFixed(3)}: {live.best_xi.join(', ')}</p></>}
      </Card>
    </>
  )
}

function Schema() {
  const r = useApi('/optimization/results')
  return <Status state={r}>{(d) => (
    <>
      <Card title="Schema Theorem on a real population" note={d.schema_analysis.note}>
        <p>E[m(H,t+1)] &gt;= m(H,t) * f(H) / f_avg * (1 - p_c * delta(H) / (L-1)) * (1 - p_m)^o(H). Each schema fixes a few genes of the best XI found; * means any value.</p>
      </Card>
      {d.schema_analysis.schemas.map((s) => (
        <Card key={s.schema} title={`Schema ${s.schema.replaceAll('*', '.').slice(0, 60)}...`} note={`order ${s.order}, defining length ${s.defining_length}`}>
          <Table rows={[{ matching_chromosomes: s.generation0.count, schema_avg_fitness: s.generation0.avg_fitness, population_avg_fitness: s.generation0.pop_avg_fitness, expected_after_selection: s.generation0.selection_expected, crossover_survival_bound: s.generation0.crossover_survival_bound, mutation_survival: s.generation0.mutation_survival, predicted_next_count: s.generation0.predicted }]} />
          <Chart data={[line(s.trace_mean_over_100_runs, 'generation', 'm_t', 'm(H,t)', COLORS.neutral), line(s.trace_mean_over_100_runs, 'generation', 'expected_after_selection', 'Expected after selection', COLORS.inn1), line(s.trace_mean_over_100_runs, 'generation', 'observed_after_selection', 'Observed after selection', COLORS.good), line(s.trace_mean_over_100_runs, 'generation', 'predicted_next', 'Theorem lower bound for t+1', COLORS.bad), line(s.trace_mean_over_100_runs, 'generation', 'observed_next', 'Observed at t+1', COLORS.inn2)]} layout={{ xaxis: axis('Generation'), yaxis: axis('Mean matching chromosomes (100 runs)') }} />
        </Card>
      ))}
    </>
  )}</Status>
}

function Lcs() {
  const r = useApi('/lcs/results')
  return <Status state={r}>{(d) => {
    const bb = d.bucket_brigade.runs[0], x = d.xcs.runs[0]
    return (
      <>
        <Card title="Environment" note={d.environment.caveat}><p>{d.environment.reward}.</p><p>Behaviour classes: {d.environment.behaviour_classes}. State: {d.environment.state_bits} bits (required rate, wickets left, phase, rate gap). Actions: {d.environment.actions.join(', ')}.</p></Card>
        <Metrics><Metric label="Bucket Brigade (test, ratio of optimal)" value={d.bucket_brigade.final_test.mean} hint={`std ${d.bucket_brigade.final_test.std}`} /><Metric label="XCS (test)" value={d.xcs.final_test.mean} hint={`std ${d.xcs.final_test.std}`} />
          {Object.entries(d.baselines_test_ratio_of_optimal).map(([k, v]) => <Metric key={k} label={k.replaceAll('_', ' ')} value={v === null ? 'n/a' : v.toFixed(3)} />)}</Metrics>
        <Grid>
          <Card title="Held-out policy quality during learning (seed 0)"><Chart data={[line(bb.curve, 'decisions', 'test', 'Bucket Brigade', COLORS.inn2), line(x.curve, 'decisions', 'test', 'XCS', COLORS.inn1)]} layout={{ xaxis: axis('Decisions'), yaxis: axis('Reward as share of optimal') }} /></Card>
          <Card title="Classifier population size"><Chart data={[line(bb.curve, 'decisions', 'population', 'Bucket Brigade', COLORS.inn2), line(x.curve, 'decisions', 'population', 'XCS', COLORS.inn1)]} layout={{ xaxis: axis('Decisions') }} /></Card>
          <Card title="Mean rule specificity (generalisation)"><Chart data={[line(bb.curve, 'decisions', 'mean_specificity', 'Bucket Brigade', COLORS.inn2), line(x.curve, 'decisions', 'mean_specificity', 'XCS', COLORS.inn1)]} layout={{ xaxis: axis('Decisions') }} /></Card>
          <Card title="XCS exploration reward"><Chart data={[line(x.curve, 'decisions', 'mean_reward_explore', 'Mean reward', COLORS.good)]} layout={{ xaxis: axis('Decisions') }} /></Card>
        </Grid>
        <Card title="Bucket Brigade numerical trace (first episode)" note="Each step: match set with bids, the winner, the bid paid to the previous winner, the environment reward and the winner's new strength."><pre className="trace">{JSON.stringify(bb.trace.slice(0, 5), null, 1)}</pre></Card>
        <Card title="XCS trace (first three steps)"><pre className="trace">{JSON.stringify(x.trace, null, 1)}</pre></Card>
        <Grid>
          <Card title="Top Bucket Brigade rules"><Table rows={bb.rules} /></Card>
          <Card title="Top XCS rules"><Table rows={x.rules} /></Card>
        </Grid>
      </>
    )
  }}</Status>
}

function SparkTab() {
  const r = useApi('/mining/spark')
  const [fmt, setFmt] = useState('ipl')
  const [model, setModel] = useState('logistic_regression')
  return (
    <Status state={r}>{(d) => {
      const sum = d.summary
      const clf = d.classification
      const fmts = Object.keys(clf)
      const activeFmt = clf[fmt] ? fmt : fmts[0]
      const fmtData = clf[activeFmt]
      const models = fmtData?.models || {}
      const modelNames = Object.keys(models)
      const activeModel = models[model] ? model : modelNames[0]
      const m = models[activeModel]
      const cmMap = {}
      ;(m?.confusion_matrix_counts || []).forEach((c) => { cmMap[`${c.label}_${c.prediction}`] = c.count })
      const fpRows = Object.entries(sum.fpgrowth || {}).map(([name, v]) => ({ transaction_set: name, ...v }))
      const clfRows = modelNames.map((n) => ({ model: n, accuracy: models[n].accuracy, roc_auc: models[n].roc_auc, fit_and_eval_seconds: models[n].fit_and_eval_seconds }))
      return (
        <>
          <Metrics>
            <Metric label="Spark version" value={sum.spark_version} hint={sum.master} />
            <Metric label="FP-Growth runtime" value={`${sum.timings_seconds?.fpgrowth}s`} />
            <Metric label="Spark ML runtime" value={`${sum.timings_seconds?.classification}s`} />
            <Metric label="Transaction sets" value={fpRows.length} />
          </Metrics>
          <Card title="Spark MLlib FP-Growth (main pipeline)" note="Executed via pyspark.ml.fpm.FPGrowth on all 10 transaction sets.">
            <Table rows={fpRows} />
          </Card>
          <Card title="Spark MLlib Chase Classification (match-UID hash 80/20 split)">
            <div className="toolbar">
              <Select label="Format" value={activeFmt} onChange={setFmt} options={fmts} />
              <Select label="Algorithm" value={activeModel} onChange={setModel} options={modelNames} />
            </div>
            <Metrics>
              <Metric label="Train matches" value={fmtData.train_matches} />
              <Metric label="Test matches" value={fmtData.test_matches} />
              <Metric label="Selected accuracy" value={pct(m?.accuracy)} />
              <Metric label="Selected ROC-AUC" value={m?.roc_auc?.toFixed(3) ?? 'n/a'} />
            </Metrics>
            <Grid>
              <Card title={`Accuracy & ROC-AUC (${activeFmt})`}>
                <Chart data={[
                  { type: 'bar', name: 'Accuracy', x: modelNames, y: modelNames.map((n) => models[n].accuracy), marker: { color: COLORS.inn1 } },
                  { type: 'bar', name: 'ROC-AUC', x: modelNames, y: modelNames.map((n) => models[n].roc_auc), marker: { color: COLORS.good } },
                ]} layout={{ barmode: 'group', yaxis: { title: { text: 'Score' }, range: [0, 1] } }} />
              </Card>
              <Card title={`Confusion matrix: ${activeModel} (${activeFmt})`}>
                <Chart data={[{ type: 'heatmap', x: ['Pred 0', 'Pred 1'], y: ['Actual 1', 'Actual 0'], z: [[cmMap['1.0_0.0'] || 0, cmMap['1.0_1.0'] || 0], [cmMap['0.0_0.0'] || 0, cmMap['0.0_1.0'] || 0]], text: [[cmMap['1.0_0.0'] || 0, cmMap['1.0_1.0'] || 0], [cmMap['0.0_0.0'] || 0, cmMap['0.0_1.0'] || 0]], texttemplate: '%{text}', colorscale: 'Blues' }]} />
              </Card>
            </Grid>
            <Table rows={clfRows} />
          </Card>
        </>
      )
    }}</Status>
  )
}
