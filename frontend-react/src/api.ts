import type {
  DashboardSnapshot,
  Evaluations,
  Forecast,
  Health,
  HistoricalPrediction,
  HorizonMetric,
  ModelMetric,
  Observation,
  Prediction,
  RiskAssessment,
} from "./types";

const configuredBase = import.meta.env.VITE_API_URL?.trim();
const defaultBase = "http://127.0.0.1:3000/api";
const normalizedBase = configuredBase || defaultBase;
const apiBase =
  import.meta.env.DEV && normalizedBase === defaultBase
    ? "/api"
    : normalizedBase.replace(/\/+$/, "");

export class ApiError extends Error {
  status?: number;

  constructor(message: string, status?: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function finiteNumber(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function text(value: unknown): string | null {
  return typeof value === "string" && value.length > 0 ? value : null;
}

function parseObservation(value: unknown): Observation | null {
  if (!isRecord(value)) return null;
  const timestamp = text(value.timestamp);
  const inlet = finiteNumber(value.inlet);
  const outlet = finiteNumber(value.outlet);
  const power = finiteNumber(value.power);
  return timestamp && inlet !== null && outlet !== null && power !== null
    ? { timestamp, inlet, outlet, power }
    : null;
}

function parseForecast(value: unknown): Forecast | null {
  if (!isRecord(value)) return null;
  const horizon = finiteNumber(value.horizon_minutes);
  const model = text(value.model_name);
  const timestamp = text(value.timestamp);
  const predicted = finiteNumber(value.predicted_outlet);
  return horizon !== null && model && timestamp && predicted !== null
    ? {
        horizon_minutes: horizon,
        model_name: model,
        timestamp,
        predicted_outlet: predicted,
      }
    : null;
}

function parseRisk(value: unknown): RiskAssessment | undefined {
  if (!isRecord(value)) return undefined;
  const classification = text(value.classification);
  const reason = text(value.reason);
  const observed = finiteNumber(value.observed_outlet);
  const predicted = finiteNumber(value.predicted_outlet);
  const difference = finiteNumber(value.temperature_difference);
  if (!classification || !reason || observed === null || predicted === null || difference === null) {
    return undefined;
  }
  let thresholds: RiskAssessment["thresholds"] = null;
  if (isRecord(value.thresholds)) {
    const warning = finiteNumber(value.thresholds.warning_c);
    const critical = finiteNumber(value.thresholds.critical_c);
    if (warning !== null && critical !== null) thresholds = { warning_c: warning, critical_c: critical };
  }
  return {
    classification,
    provisional: value.provisional === true,
    observed_outlet: observed,
    predicted_outlet: predicted,
    temperature_difference: difference,
    thresholds,
    reason,
  };
}

function parseMetric(value: unknown): ModelMetric | null {
  if (!isRecord(value)) return null;
  const model = text(value.model);
  const mae = finiteNumber(value.mae);
  const rmse = finiteNumber(value.rmse);
  const r2 = finiteNumber(value.r2);
  return model && mae !== null && rmse !== null && r2 !== null
    ? { model, mae, rmse, r2 }
    : null;
}

async function request(path: string, init?: RequestInit): Promise<unknown> {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 15000);
  try {
    const response = await fetch(`${apiBase}${path}`, {
      ...init,
      credentials: "include",
      signal: controller.signal,
      headers: {
        ...(init?.body ? { "Content-Type": "application/json" } : {}),
        ...init?.headers,
      },
    });
    const payload: unknown = await response.json().catch(() => null);
    if (!response.ok && !(path === "/health" && response.status === 503)) {
      const message =
        isRecord(payload) && typeof payload.error === "string"
          ? payload.error
          : `The dashboard API returned ${response.status}.`;
      throw new ApiError(message, response.status);
    }
    return payload;
  } catch (error) {
    if (error instanceof ApiError) throw error;
    if (error instanceof DOMException && error.name === "AbortError") {
      throw new ApiError("The dashboard API request timed out.");
    }
    throw new ApiError("Could not reach the dashboard API. Check that the backend is running.");
  } finally {
    window.clearTimeout(timeout);
  }
}

export async function fetchDashboard(): Promise<DashboardSnapshot> {
  const value = await request("/dashboard");
  if (!isRecord(value)) throw new ApiError("Dashboard response has an invalid format.");
  const timestamp = text(value.timestamp);
  const inlet = finiteNumber(value.inlet);
  const outlet = finiteNumber(value.outlet);
  const power = finiteNumber(value.power);
  if (!timestamp || inlet === null || outlet === null || power === null) {
    throw new ApiError("Dashboard response is missing numeric sensor aggregates.");
  }
  return { timestamp, inlet, outlet, power };
}

export async function fetchObservations(): Promise<Observation[]> {
  const value = await request("/observations");
  if (!isRecord(value) || !Array.isArray(value.observations)) {
    throw new ApiError("Observation response has an invalid format.");
  }
  return value.observations.map(parseObservation).filter((row): row is Observation => row !== null);
}

export async function fetchHistory(limit: number): Promise<Observation[]> {
  const value = await request(`/history?limit=${encodeURIComponent(limit)}`);
  if (!isRecord(value) || !Array.isArray(value.observations)) {
    throw new ApiError("History response has an invalid format.");
  }
  return value.observations.map(parseObservation).filter((row): row is Observation => row !== null);
}

export async function fetchPredictions(): Promise<HistoricalPrediction[]> {
  const value = await request("/predictions");
  if (!Array.isArray(value)) throw new ApiError("Prediction history response has an invalid format.");
  return value.flatMap((item): HistoricalPrediction[] => {
    if (!isRecord(item)) return [];
    const timestamp = text(item.timestamp);
    const actual = finiteNumber(item.actual);
    const predicted = finiteNumber(item.predicted);
    return timestamp && actual !== null && predicted !== null
      ? [{ timestamp, actual, predicted }]
      : [];
  });
}

export async function fetchEvaluations(): Promise<Evaluations> {
  const value = await request("/evaluations");
  if (!isRecord(value)) throw new ApiError("Evaluation response has an invalid format.");
  const comparison = Array.isArray(value.model_comparison)
    ? value.model_comparison.map(parseMetric).filter((row): row is ModelMetric => row !== null)
    : [];
  const multiStep: HorizonMetric[] = Array.isArray(value.multi_step)
    ? value.multi_step.flatMap((item) => {
        const metric = parseMetric(item);
        const horizon = isRecord(item) ? finiteNumber(item.horizon_minutes) : null;
        return metric && horizon !== null ? [{ ...metric, horizon_minutes: horizon }] : [];
      })
    : [];
  const method = text(value.evaluation_method);
  const start = text(value.test_period_start);
  const end = text(value.test_period_end);
  const target = text(value.target);
  const folds = finiteNumber(value.fold_count);
  if (!method || !start || !end || !target || folds === null) {
    throw new ApiError("Evaluation response is missing its metadata.");
  }
  return {
    evaluation_method: method,
    fold_count: folds,
    test_period_start: start,
    test_period_end: end,
    target,
    model_comparison: comparison,
    multi_step: multiStep,
  };
}

export async function fetchHealth(): Promise<Health> {
  const value = await request("/health");
  if (!isRecord(value)) throw new ApiError("Health response has an invalid format.");
  return {
    status: text(value.status) || "unknown",
    sensor_data: text(value.sensor_data) || "unknown",
    ann_model: text(value.ann_model) || "unknown",
    forecast_models: text(value.forecast_models) || "unknown",
  };
}

export async function requestForecast(observations: Observation[]): Promise<Forecast[]> {
  const value = await request("/forecast", {
    method: "POST",
    body: JSON.stringify({ observations }),
  });
  if (!isRecord(value) || !Array.isArray(value.forecasts)) {
    throw new ApiError("Forecast response has an invalid format.");
  }
  return value.forecasts.map(parseForecast).filter((row): row is Forecast => row !== null);
}

export async function requestPrediction(observations: Observation[]): Promise<Prediction> {
  const value = await request("/predict", {
    method: "POST",
    body: JSON.stringify({ observations }),
  });
  const forecast = parseForecast(value);
  if (!forecast) throw new ApiError("Prediction response has an invalid format.");
  return {
    ...forecast,
    risk: isRecord(value) ? parseRisk(value.risk) : undefined,
  };
}

export async function login(username: string, password: string): Promise<void> {
  await request("/login", {
    method: "POST",
    body: JSON.stringify({ username, password }),
  });
}

export async function logout(): Promise<void> {
  await request("/logout", { method: "POST" });
}
