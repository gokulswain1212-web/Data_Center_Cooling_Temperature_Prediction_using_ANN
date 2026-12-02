import { useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent, ReactNode } from "react";
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, Legend, Line, LineChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import {
  Activity, ArrowRight, BarChart3, Check, ChevronDown, Clock3, Cpu,
  Database, Gauge, RefreshCw, ShieldAlert, Snowflake, Thermometer,
  Zap,
} from "lucide-react";
import {
  ApiError, fetchDashboard, fetchEvaluations, fetchHealth, fetchHistory,
  fetchObservations, fetchPredictions, login, logout, requestForecast,
  requestPrediction,
} from "./api";
import type {
  DashboardSnapshot, Evaluations, Forecast, Health, HistoricalPrediction,
  Observation, PageId, Prediction,
} from "./types";
import {
  MetricCard, PageHeading, Panel, Sidebar, StateMessage, Topbar,
} from "./components";

type DataKey = "dashboard" | "observations" | "history" | "predictions" | "evaluations" | "health";
type DataErrors = Partial<Record<DataKey, string>>;
const numberFormat = new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 });
const formatNumber = (value: number, digits = 2) => value.toLocaleString(undefined, {
  minimumFractionDigits: digits,
  maximumFractionDigits: digits,
});
const formatDate = (timestamp: string) => new Date(timestamp).toLocaleString(undefined, {
  month: "short", day: "numeric", hour: "2-digit", minute: "2-digit",
});
const formatShortDate = (timestamp: string) => new Date(timestamp).toLocaleDateString(undefined, {
  month: "short", day: "numeric",
});

function App() {
  const [page, setPage] = useState<PageId>("overview");
  const [dashboard, setDashboard] = useState<DashboardSnapshot | null>(null);
  const [observations, setObservations] = useState<Observation[]>([]);
  const [history, setHistory] = useState<Observation[]>([]);
  const [predictions, setPredictions] = useState<HistoricalPrediction[]>([]);
  const [evaluations, setEvaluations] = useState<Evaluations | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [errors, setErrors] = useState<DataErrors>({});
  const [loading, setLoading] = useState<Record<DataKey, boolean>>({
    dashboard: true, observations: true, history: true, predictions: true, evaluations: true, health: true,
  });
  const [refreshing, setRefreshing] = useState(false);
  const [historyLimit, setHistoryLimit] = useState(144);
  const historyLimitRef = useRef(144);
  const [forecasts, setForecasts] = useState<Forecast[]>([]);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [predicting, setPredicting] = useState(false);
  const [forecastError, setForecastError] = useState("");
  const [mobileOpen, setMobileOpen] = useState(false);
  const [needsLogin, setNeedsLogin] = useState(false);
  const [loginError, setLoginError] = useState("");
  const [loggingIn, setLoggingIn] = useState(false);

  const loadPart = useCallback(async <T,>(
    key: DataKey,
    fetcher: () => Promise<T>,
    setter: (value: T) => void,
  ) => {
    setLoading((current) => ({ ...current, [key]: true }));
    try {
      const result = await fetcher();
      setter(result);
      setErrors((current) => ({ ...current, [key]: undefined }));
      if (key === "dashboard" || key === "observations") setNeedsLogin(false);
    } catch (error) {
      const message = error instanceof Error ? error.message : "The request failed.";
      setErrors((current) => ({ ...current, [key]: message }));
      if (error instanceof ApiError && error.status === 401) setNeedsLogin(true);
    } finally {
      setLoading((current) => ({ ...current, [key]: false }));
    }
  }, []);

  const refresh = useCallback(async () => {
    setRefreshing(true);
    await Promise.all([
      loadPart("dashboard", fetchDashboard, setDashboard),
      loadPart("observations", fetchObservations, setObservations),
      loadPart("history", () => fetchHistory(historyLimitRef.current), setHistory),
      loadPart("predictions", fetchPredictions, setPredictions),
      loadPart("evaluations", fetchEvaluations, setEvaluations),
      loadPart("health", fetchHealth, setHealth),
    ]);
    setRefreshing(false);
  }, [loadPart]);

  useEffect(() => { void refresh(); }, [refresh]);

  const refreshHistory = (limit: number) => {
    historyLimitRef.current = limit;
    setHistoryLimit(limit);
    void loadPart("history", () => fetchHistory(limit), setHistory);
  };

  const runPrediction = async () => {
    if (observations.length === 0) {
      setForecastError(errors.observations || "No actual observations are available to forecast from.");
      return;
    }
    setPredicting(true);
    setForecastError("");
    try {
      const [predictionResult, forecastResult] = await Promise.allSettled([
        requestPrediction(observations),
        requestForecast(observations),
      ]);
      const failures: string[] = [];
      for (const result of [predictionResult, forecastResult]) {
        if (result.status === "rejected") {
          failures.push(result.reason instanceof Error ? result.reason.message : "A forecast request failed.");
          if (result.reason instanceof ApiError && result.reason.status === 401) setNeedsLogin(true);
        }
      }
      if (predictionResult.status === "fulfilled") setPrediction(predictionResult.value);
      if (forecastResult.status === "fulfilled") setForecasts(forecastResult.value);
      setForecastError(failures.join(" "));
    } catch (error) {
      setForecastError(error instanceof Error ? error.message : "Prediction request failed.");
      if (error instanceof ApiError && error.status === 401) setNeedsLogin(true);
    } finally {
      setPredicting(false);
    }
  };

  const signOut = async () => {
    try {
      await logout();
    } catch {
      // The local view is still cleared if the backend session has already expired.
    }
    setNeedsLogin(true);
    setPrediction(null);
    setForecasts([]);
  };

  const submitLogin = async (username: string, password: string) => {
    setLoggingIn(true);
    setLoginError("");
    try {
      await login(username, password);
      setNeedsLogin(false);
      await refresh();
    } catch (error) {
      setLoginError(error instanceof Error ? error.message : "Sign-in failed.");
    } finally {
      setLoggingIn(false);
    }
  };

  const common = {
    dashboard, observations, history, predictions, evaluations, health, errors, loading,
    historyLimit, onHistoryLimitChange: refreshHistory, onRunPrediction: runPrediction,
    predicting, prediction, forecasts, forecastError,
  };
  const pageContents = page === "overview" ? <OverviewPage {...common} />
    : page === "monitoring" ? <MonitoringPage {...common} />
      : page === "prediction" ? <PredictionPage {...common} />
        : page === "history" ? <HistoryPage {...common} />
          : <PerformancePage {...common} />;

  return (
    <div className="app-shell">
      <Sidebar page={page} onNavigate={setPage} health={health} mobileOpen={mobileOpen} onClose={() => setMobileOpen(false)} />
      <main className="main-area">
        <Topbar page={page} timestamp={dashboard?.timestamp} refreshing={refreshing}
          onRefresh={() => void refresh()} onMenu={() => setMobileOpen(true)} onSignOut={() => void signOut()} />
        <div className="page-content">{pageContents}
          <footer className="page-footer"><span>Cooling Intelligence</span><span>Sensor values shown are dataset readings, not live telemetry.</span></footer>
        </div>
      </main>
      {needsLogin && <LoginDialog error={loginError} loading={loggingIn} onSubmit={submitLogin} />}
    </div>
  );
}

interface PageProps {
  dashboard: DashboardSnapshot | null;
  observations: Observation[];
  history: Observation[];
  predictions: HistoricalPrediction[];
  evaluations: Evaluations | null;
  health: Health | null;
  errors: DataErrors;
  loading: Record<DataKey, boolean>;
  historyLimit: number;
  onHistoryLimitChange: (limit: number) => void;
  onRunPrediction: () => void;
  predicting: boolean;
  prediction: Prediction | null;
  forecasts: Forecast[];
  forecastError: string;
}

function OverviewPage(props: PageProps) {
  const { dashboard, history, observations, errors, loading, onRunPrediction,
    predicting, prediction, forecasts, forecastError } = props;
  return <>
    <PageHeading eyebrow="SYSTEM OVERVIEW" title="Cooling at a glance"
      action={<span className="data-badge"><span /> Historical dataset</span>} />
    <div className="metric-grid">
      <MetricCard label="Mean inlet temperature" value={dashboard ? formatNumber(dashboard.inlet) : "—"} unit="°C" icon={<Thermometer />} accent="accent-cyan" detail="Latest dataset observation" />
      <MetricCard label="Mean outlet temperature" value={dashboard ? formatNumber(dashboard.outlet) : "—"} unit="°C" icon={<Snowflake />} accent="accent-violet" detail="Latest dataset observation" />
      <MetricCard label="Mean power consumption" value={dashboard ? formatNumber(dashboard.power) : "—"} unit="W" icon={<Zap />} accent="accent-amber" detail="Latest dataset observation" />
      <MetricCard label="Input observations" value={observations.length ? numberFormat.format(observations.length) : "—"} icon={<Database />} accent="accent-green" detail="Actual values supplied by API" />
    </div>
    <div className="content-grid overview-grid">
      <Panel title="Temperature history" description="Inlet and outlet values from historical sensor records." className="panel-span-two">
        <DataState loading={loading.history} error={errors.history} empty={!history.length} emptyText="No historical observations are available.">
          <TemperatureChart data={history} />
        </DataState>
      </Panel>
      <Panel title="Latest observation" description={dashboard ? formatDate(dashboard.timestamp) : "No timestamp available"}>
        {dashboard ? <div className="latest-observation">
          <div><span>Inlet</span><strong>{formatNumber(dashboard.inlet)} <small>°C</small></strong></div>
          <div><span>Outlet</span><strong>{formatNumber(dashboard.outlet)} <small>°C</small></strong></div>
          <div><span>Power</span><strong>{formatNumber(dashboard.power)} <small>W</small></strong></div>
          <p><Clock3 size={14} /> Dataset observation · Not a live sensor feed</p>
        </div> : <DataState loading={loading.dashboard} error={errors.dashboard} empty={!errors.dashboard} emptyText="Dashboard aggregates are unavailable." />}
      </Panel>
      <Panel title="ANN prediction" description="On-demand estimate using the latest 12 actual readings">
        {prediction ? <PredictionSummary prediction={prediction} /> : <div className="prompt-card">
          <div className="prompt-icon"><Gauge size={21} /></div><div><strong>Forecast with the ANN</strong><span>Uses actual observations returned by the backend.</span></div>
          <button className="button button-primary" disabled={predicting || !observations.length} onClick={onRunPrediction}>
            {predicting ? <RefreshCw size={15} className="spin" /> : <ArrowRight size={15} />} {predicting ? "Running…" : "Run prediction"}
          </button>
        </div>}
        {forecastError && <p className="inline-error">{forecastError}</p>}
      </Panel>
      <Panel title="Forecast horizons" description="Direct model output · generated on demand" className="panel-span-two">
        {forecasts.length ? <ForecastCards forecasts={forecasts} /> : <div className="empty-inline"><Clock3 size={17} />No forecasts generated yet. Run a prediction to request the available horizons.</div>}
      </Panel>
      <Panel title="Model readiness" description="Reported by the backend health endpoint">
        {loading.health && !props.health ? <StateMessage kind="loading" title="Checking backend status…" /> : props.health ? <HealthSummary health={props.health} /> : <DataState error={errors.health} loading={false} empty={!errors.health} emptyText="Health status unavailable." />}
      </Panel>
    </div>
  </>;
}

function MonitoringPage(props: PageProps) {
  const { dashboard, observations, errors, loading } = props;
  return <>
    <PageHeading eyebrow="SENSOR OBSERVATIONS" title="Latest sensor readings"
      action={<span className="data-badge data-badge-muted"><Activity size={13} /> Historical data · not live</span>} />
    <div className="notice-banner"><ShieldAlert size={18} /><div><strong>No live telemetry connection</strong><span>Readings below are historical dataset aggregates provided by the backend, not real-time sensor values.</span></div></div>
    <div className="metric-grid metric-grid-three">
      <MetricCard label="Inlet temperature" value={dashboard ? formatNumber(dashboard.inlet) : "—"} unit="°C" icon={<Thermometer />} accent="accent-cyan" detail={dashboard ? `Observed ${formatDate(dashboard.timestamp)}` : "Latest aggregate unavailable"} />
      <MetricCard label="Outlet temperature" value={dashboard ? formatNumber(dashboard.outlet) : "—"} unit="°C" icon={<Snowflake />} accent="accent-violet" detail={dashboard ? `Observed ${formatDate(dashboard.timestamp)}` : "Latest aggregate unavailable"} />
      <MetricCard label="Power consumption" value={dashboard ? formatNumber(dashboard.power) : "—"} unit="W" icon={<Zap />} accent="accent-amber" detail={dashboard ? `Observed ${formatDate(dashboard.timestamp)}` : "Latest aggregate unavailable"} />
    </div>
    <Panel title="Latest input sequence" description="Actual observations used by the prediction endpoint">
      <DataState loading={loading.observations} error={errors.observations} empty={!observations.length} emptyText="The backend returned no observations.">
        <ObservationTable observations={observations} />
      </DataState>
    </Panel>
    <Panel title="Recent sensor trend" description="Historical inlet and outlet temperatures">
      <DataState loading={loading.history} error={errors.history} empty={!props.history.length} emptyText="No historical readings are available.">
        <TemperatureChart data={props.history} />
      </DataState>
    </Panel>
  </>;
}

function PredictionPage(props: PageProps) {
  const { observations, loading, errors, onRunPrediction, predicting, prediction, forecasts, forecastError, evaluations } = props;
  return <>
    <PageHeading eyebrow="INFERENCE" title="Temperature prediction"
      action={<button className="button button-primary" disabled={predicting || loading.observations || !observations.length} onClick={onRunPrediction}>
        {predicting ? <RefreshCw size={15} className="spin" /> : <RefreshCw size={15} />} {predicting ? "Predicting…" : "Generate forecasts"}
      </button>} />
    <div className="notice-banner"><Database size={18} /><div><strong>Inference uses actual backend observations</strong><span>Predictions are requested from saved models and are not fabricated or calculated in the browser.</span></div></div>
    {forecastError && <StateMessage kind="error" title="Forecast unavailable" detail={forecastError} />}
    <div className="content-grid prediction-grid">
      <Panel title="ANN next-step prediction" description="10-minute outlet-temperature estimate">
        {prediction ? <PredictionSummary prediction={prediction} /> : <DataState loading={predicting} error="" empty={!predicting} emptyText="Generate a forecast to see the ANN result." />}
      </Panel>
      <Panel title="Cooling threshold assessment" description="Only available when reported by the backend prediction response">
        {prediction?.risk ? <RiskCard prediction={prediction} /> : <div className="empty-inline"><ShieldAlert size={17} />{prediction ? "No risk assessment was included in this response." : "No risk assessment until a prediction has been generated."}</div>}
      </Panel>
      <Panel title="Direct forecast horizons" description="Backend model predictions and target timestamps" className="panel-span-two">
        {forecasts.length ? <ForecastCards forecasts={forecasts} evaluations={evaluations} /> : <div className="empty-inline"><Clock3 size={17} />No horizon predictions are available yet.</div>}
      </Panel>
      <Panel title="Prediction input sequence" description="The latest observations passed to the inference API" className="panel-span-two">
        <DataState loading={loading.observations} error={errors.observations} empty={!observations.length} emptyText="No input observations are available.">
          <ObservationTable observations={observations} />
        </DataState>
      </Panel>
    </div>
  </>;
}

function HistoryPage(props: PageProps) {
  const { history, loading, errors, historyLimit, onHistoryLimitChange } = props;
  const selector = <label className="select-control"><span>Period</span><select value={historyLimit} onChange={(event) => onHistoryLimitChange(Number(event.target.value))}>
    <option value={144}>24 hours</option><option value={1008}>7 days</option><option value={4320}>30 days</option>
  </select><ChevronDown size={14} /></label>;
  return <>
    <PageHeading eyebrow="HISTORICAL DATA" title="Historical analytics" action={selector} />
    <div className="metric-grid metric-grid-three">
      <MetricCard label="Records in view" value={history.length ? numberFormat.format(history.length) : "—"} icon={<Database />} accent="accent-cyan" detail="Actual returned records" />
      <MetricCard label="Latest inlet" value={history.length ? formatNumber(history[history.length - 1].inlet) : "—"} unit={history.length ? "°C" : undefined} icon={<Thermometer />} accent="accent-violet" detail="From selected history range" />
      <MetricCard label="Latest outlet" value={history.length ? formatNumber(history[history.length - 1].outlet) : "—"} unit={history.length ? "°C" : undefined} icon={<Snowflake />} accent="accent-green" detail="From selected history range" />
    </div>
    <Panel title="Inlet and outlet temperature" description="Values are returned directly from historical sensor records.">
      <DataState loading={loading.history} error={errors.history} empty={!history.length} emptyText="No sensor history exists for this period.">
        <TemperatureChart data={history} />
      </DataState>
    </Panel>
    <Panel title="Temperature and power history" description="Historical power consumption values in watts">
      <DataState loading={loading.history} error={errors.history} empty={!history.length} emptyText="No sensor history exists for this period.">
        <PowerChart data={history} />
      </DataState>
    </Panel>
    <Panel title="Historical observation records" description={`Showing ${history.length} records returned for this period.`}>
      <DataState loading={loading.history} error={errors.history} empty={!history.length} emptyText="No historical observations are available.">
        <ObservationTable observations={history} />
      </DataState>
    </Panel>
  </>;
}

function PerformancePage(props: PageProps) {
  const { evaluations, predictions, loading, errors } = props;
  return <>
    <PageHeading eyebrow="VALIDATION & EVALUATION" title="Model performance" />
    {evaluations && <div className="evaluation-meta"><BarChart3 size={16} /><span>{evaluations.evaluation_method} · {evaluations.fold_count} folds</span><span>Test period: {formatShortDate(evaluations.test_period_start)} – {formatShortDate(evaluations.test_period_end)}</span><span>Target: {evaluations.target}</span></div>}
    <Panel title="Actual vs predicted outlet temperature" description="Historical ANN holdout records from the predictions endpoint">
      <DataState loading={loading.predictions} error={errors.predictions} empty={!predictions.length} emptyText="No held-out predictions are available.">
        <PredictionChart data={predictions} />
      </DataState>
    </Panel>
    <Panel title="Model comparison" description="Reported validation metrics; lower MAE and RMSE indicate smaller errors.">
      <DataState loading={loading.evaluations} error={errors.evaluations} empty={!evaluations?.model_comparison.length} emptyText="No model comparison metrics are available.">
        {evaluations && <MetricComparisonChart metrics={evaluations.model_comparison} />}
        {evaluations && <MetricsTable rows={evaluations.model_comparison} />}
      </DataState>
    </Panel>
    <Panel title="Multi-horizon validation" description="Walk-forward evaluation values returned by the backend">
      <DataState loading={loading.evaluations} error={errors.evaluations} empty={!evaluations?.multi_step.length} emptyText="No multi-horizon evaluation metrics are available.">
        {evaluations && <HorizonTable rows={evaluations.multi_step} />}
      </DataState>
    </Panel>
  </>;
}

function DataState({ loading, error, empty, emptyText, children }: {
  loading: boolean; error?: string; empty: boolean; emptyText: string; children?: ReactNode;
}) {
  if (loading) return <StateMessage kind="loading" title="Loading data…" />;
  if (error) return <StateMessage kind="error" title="Unable to load data" detail={error} />;
  if (empty) return <StateMessage kind="empty" title={emptyText} />;
  return <>{children}</>;
}

function TemperatureChart({ data }: { data: Observation[] }) {
  const chartData = data.map((item) => ({ ...item, label: formatShortDate(item.timestamp) }));
  return <div className="chart-container"><ResponsiveContainer width="100%" height={290}>
    <AreaChart data={chartData} margin={{ top: 10, right: 12, left: -18, bottom: 0 }}>
      <defs><linearGradient id="inletFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#52c8e8" stopOpacity={0.2} /><stop offset="95%" stopColor="#52c8e8" stopOpacity={0} /></linearGradient>
        <linearGradient id="outletFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#aa8cf5" stopOpacity={0.17} /><stop offset="95%" stopColor="#aa8cf5" stopOpacity={0} /></linearGradient></defs>
      <CartesianGrid stroke="#ffffff0c" vertical={false} />
      <XAxis dataKey="label" tick={{ fill: "#8294aa", fontSize: 11 }} axisLine={false} tickLine={false} minTickGap={32} />
      <YAxis tick={{ fill: "#8294aa", fontSize: 11 }} axisLine={false} tickLine={false} domain={["auto", "auto"]} />
      <Tooltip content={<ChartTooltip />} /><Legend iconType="circle" wrapperStyle={{ color: "#a9b8cb", fontSize: 12, paddingTop: 10 }} />
      <Area type="monotone" dataKey="inlet" name="Inlet temperature" stroke="#52c8e8" strokeWidth={2} fill="url(#inletFill)" dot={false} activeDot={{ r: 4 }} />
      <Area type="monotone" dataKey="outlet" name="Outlet temperature" stroke="#aa8cf5" strokeWidth={2} fill="url(#outletFill)" dot={false} activeDot={{ r: 4 }} />
    </AreaChart>
  </ResponsiveContainer></div>;
}

function PowerChart({ data }: { data: Observation[] }) {
  const chartData = data.map((item) => ({ ...item, label: formatShortDate(item.timestamp) }));
  return <div className="chart-container"><ResponsiveContainer width="100%" height={260}>
    <LineChart data={chartData} margin={{ top: 10, right: 12, left: -18, bottom: 0 }}>
      <CartesianGrid stroke="#ffffff0c" vertical={false} /><XAxis dataKey="label" tick={{ fill: "#8294aa", fontSize: 11 }} axisLine={false} tickLine={false} minTickGap={32} />
      <YAxis tick={{ fill: "#8294aa", fontSize: 11 }} axisLine={false} tickLine={false} domain={["auto", "auto"]} />
      <Tooltip content={<ChartTooltip />} /><Line type="monotone" dataKey="power" name="Power consumption (W)" stroke="#efb862" strokeWidth={2} dot={false} activeDot={{ r: 4 }} />
    </LineChart>
  </ResponsiveContainer></div>;
}

function PredictionChart({ data }: { data: HistoricalPrediction[] }) {
  const chartData = data.map((item) => ({ ...item, label: formatShortDate(item.timestamp) }));
  return <div className="chart-container"><ResponsiveContainer width="100%" height={290}>
    <LineChart data={chartData} margin={{ top: 10, right: 12, left: -18, bottom: 0 }}>
      <CartesianGrid stroke="#ffffff0c" vertical={false} /><XAxis dataKey="label" tick={{ fill: "#8294aa", fontSize: 11 }} axisLine={false} tickLine={false} minTickGap={32} />
      <YAxis tick={{ fill: "#8294aa", fontSize: 11 }} axisLine={false} tickLine={false} domain={["auto", "auto"]} />
      <Tooltip content={<ChartTooltip />} /><Legend iconType="circle" wrapperStyle={{ color: "#a9b8cb", fontSize: 12, paddingTop: 10 }} />
      <Line type="monotone" dataKey="actual" name="Actual outlet" stroke="#52c8e8" strokeWidth={2} dot={false} activeDot={{ r: 3 }} />
      <Line type="monotone" dataKey="predicted" name="ANN prediction" stroke="#efb862" strokeWidth={2} dot={false} activeDot={{ r: 3 }} />
    </LineChart>
  </ResponsiveContainer></div>;
}

function MetricComparisonChart({ metrics }: { metrics: NonNullable<Evaluations>["model_comparison"] }) {
  return <div className="chart-container chart-container-compact"><ResponsiveContainer width="100%" height={210}>
    <BarChart data={metrics} margin={{ top: 8, right: 12, left: -18, bottom: 0 }}>
      <CartesianGrid stroke="#ffffff0c" vertical={false} /><XAxis dataKey="model" tick={{ fill: "#9aabc0", fontSize: 10 }} axisLine={false} tickLine={false} />
      <YAxis tick={{ fill: "#8294aa", fontSize: 10 }} axisLine={false} tickLine={false} /><Tooltip content={<ChartTooltip />} /><Legend iconType="circle" wrapperStyle={{ color: "#a9b8cb", fontSize: 12 }} />
      <Bar dataKey="mae" name="MAE (°C)" fill="#54c5de" radius={[4, 4, 0, 0]} />
      <Bar dataKey="rmse" name="RMSE (°C)" fill="#a88aef" radius={[4, 4, 0, 0]} />
    </BarChart>
  </ResponsiveContainer></div>;
}

function ChartTooltip({ active, payload, label }: { active?: boolean; payload?: { name?: string; value?: string | number; color?: string }[]; label?: string }) {
  if (!active || !payload?.length) return null;
  return <div className="chart-tooltip"><strong>{label}</strong>{payload.map((item, index) =>
    <span key={`${item.name}-${index}`}><i style={{ backgroundColor: item.color }} />{item.name}: {typeof item.value === "number" ? formatNumber(item.value, 3) : item.value}</span>)}</div>;
}

function ObservationTable({ observations }: { observations: Observation[] }) {
  return <div className="table-scroll"><table><thead><tr><th>Observation time</th><th>Inlet (°C)</th><th>Outlet (°C)</th><th>Power (W)</th><th>Data source</th></tr></thead>
    <tbody>{observations.slice().reverse().map((row, index) => <tr key={`${row.timestamp}-${index}`}><td>{formatDate(row.timestamp)}</td><td>{formatNumber(row.inlet)}</td><td>{formatNumber(row.outlet)}</td><td>{numberFormat.format(row.power)}</td><td><span className="table-status"><span />Dataset</span></td></tr>)}</tbody>
  </table></div>;
}

function PredictionSummary({ prediction }: { prediction: Prediction }) {
  return <div className="prediction-result"><div className="result-icon"><Thermometer size={24} /></div>
    <div><span>Predicted outlet temperature</span><strong>{formatNumber(prediction.predicted_outlet)}<small>°C</small></strong>
      <p>{prediction.model_name} · target {formatDate(prediction.timestamp)}</p></div>
  </div>;
}

function ForecastCards({ forecasts, evaluations }: { forecasts: Forecast[]; evaluations?: Evaluations | null }) {
  const sorted = forecasts.slice().sort((a, b) => a.horizon_minutes - b.horizon_minutes);
  return <div className="forecast-card-grid">{sorted.map((forecast) => {
    const metric = evaluations?.multi_step.find((row) => row.horizon_minutes === forecast.horizon_minutes && row.model === forecast.model_name);
    return <article className="forecast-card" key={`${forecast.horizon_minutes}-${forecast.model_name}`}>
      <div className="forecast-card-header"><span>{forecast.horizon_minutes} min</span><Clock3 size={15} /></div>
      <strong>{formatNumber(forecast.predicted_outlet)}<small>°C</small></strong><span className="forecast-model">{forecast.model_name}</span>
      <span className="forecast-time">Target · {formatDate(forecast.timestamp)}</span>
      {metric && <span className="forecast-validation">Walk-forward MAE {formatNumber(metric.mae, 4)} °C</span>}
    </article>;
  })}</div>;
}

function RiskCard({ prediction }: { prediction: Prediction }) {
  const risk = prediction.risk!;
  const kind = risk.classification.toLowerCase();
  return <div className="risk-card"><span className={`risk-pill risk-${kind}`}><ShieldAlert size={14} />{risk.classification}{risk.provisional ? " · provisional" : ""}</span>
    <div className="risk-values"><div><span>Observed outlet</span><strong>{formatNumber(risk.observed_outlet)} °C</strong></div>
      <div><span>Predicted outlet</span><strong>{formatNumber(risk.predicted_outlet)} °C</strong></div>
      <div><span>Difference</span><strong>{risk.temperature_difference > 0 ? "+" : ""}{formatNumber(risk.temperature_difference)} °C</strong></div></div>
    <p>{risk.reason}</p>{risk.thresholds && <small>Provisional limits only: warning {formatNumber(risk.thresholds.warning_c)} °C · critical {formatNumber(risk.thresholds.critical_c)} °C</small>}
  </div>;
}

function HealthSummary({ health }: { health: Health }) {
  const items = [["Sensor dataset", health.sensor_data], ["ANN model", health.ann_model], ["Forecast models", health.forecast_models]];
  return <div className="health-list">{items.map(([label, status]) => <div key={label}><span>{label}</span><strong className={status === "available" ? "status-available" : "status-missing"}><span />{status}</strong></div>)}</div>;
}

function MetricsTable({ rows }: { rows: NonNullable<Evaluations>["model_comparison"] }) {
  return <div className="table-scroll"><table><thead><tr><th>Model</th><th>MAE (°C)</th><th>RMSE (°C)</th><th>R²</th></tr></thead>
    <tbody>{rows.map((row) => <tr key={row.model}><td><span className="model-name"><Cpu size={14} />{row.model}</span></td><td>{formatNumber(row.mae, 4)}</td><td>{formatNumber(row.rmse, 4)}</td><td>{formatNumber(row.r2, 4)}</td></tr>)}</tbody>
  </table></div>;
}

function HorizonTable({ rows }: { rows: NonNullable<Evaluations>["multi_step"] }) {
  const sorted = rows.slice().sort((a, b) => a.horizon_minutes - b.horizon_minutes || a.model.localeCompare(b.model));
  return <div className="table-scroll"><table><thead><tr><th>Horizon</th><th>Model</th><th>MAE (°C)</th><th>RMSE (°C)</th><th>R²</th></tr></thead>
    <tbody>{sorted.map((row, index) => <tr key={`${row.horizon_minutes}-${row.model}-${index}`}><td>{row.horizon_minutes} min</td><td>{row.model}</td><td>{formatNumber(row.mae, 4)}</td><td>{formatNumber(row.rmse, 4)}</td><td>{formatNumber(row.r2, 4)}</td></tr>)}</tbody>
  </table></div>;
}

function LoginDialog({ error, loading, onSubmit }: {
  error: string; loading: boolean; onSubmit: (username: string, password: string) => Promise<void>;
}) {
  const [username, setUsername] = useState("gokul swain");
  const [password, setPassword] = useState("");
  const submit = (event: FormEvent) => {
    event.preventDefault();
    void onSubmit(username, password);
  };
  return <div className="login-backdrop"><form className="login-dialog" onSubmit={submit}>
    <div className="login-brand"><span><Snowflake size={22} /></span><div><strong>CoolSense</strong><small>DATA CENTER INTELLIGENCE</small></div></div>
    <h2>Sign in to your dashboard</h2><p>Use your configured dashboard credentials to connect to the backend.</p>
    <label>Username<input autoComplete="username" value={username} onChange={(event) => setUsername(event.target.value)} required /></label>
    <label>Password<input type="password" autoComplete="current-password" value={password} onChange={(event) => setPassword(event.target.value)} required /></label>
    {error && <div className="login-error" role="alert">{error}</div>}
    <button className="button button-primary login-submit" disabled={loading}>{loading ? <RefreshCw size={15} className="spin" /> : <Check size={15} />}{loading ? "Signing in…" : "Sign in"}</button>
    <span className="login-footnote">Session cookies remain managed by the backend.</span>
  </form></div>;
}

export default App;
