import axios, { AxiosError, type AxiosResponse } from "axios";
import { config } from "../config/env";

const client = axios.create({
  baseURL: config.pythonApiUrl,
  timeout: config.pythonApiTimeoutMs,
  headers: { Accept: "application/json" },
  maxBodyLength: 64 * 1024,
  maxContentLength: 10 * 1024 * 1024,
});

export interface UpstreamResult {
  status: number;
  data: unknown;
  setCookie?: string[];
}

export class PythonApiError extends Error {
  constructor(
    message: string,
    public readonly status: number,
    public readonly data: unknown,
  ) {
    super(message);
    this.name = "PythonApiError";
  }
}

async function forward(
  path: string,
  method: "GET" | "POST",
  cookie?: string,
  body?: unknown,
): Promise<UpstreamResult> {
  try {
    const response: AxiosResponse<unknown> = await client.request({
      url: path,
      method,
      data: body,
      headers: cookie ? { Cookie: cookie } : undefined,
      validateStatus: () => true,
    });
    return {
      status: response.status,
      data: response.data,
      setCookie: response.headers["set-cookie"],
    };
  } catch (error) {
    if (axios.isAxiosError(error)) {
      const axiosError = error as AxiosError;
      const message = axiosError.code === "ECONNABORTED"
        ? "The Python API request timed out."
        : "Could not reach the Python API.";
      throw new PythonApiError(message, 502, { error: message });
    }
    throw error;
  }
}

export const pythonApi = {
  health: () => forward("/api/health", "GET"),
  login: (body: unknown) => forward("/api/login", "POST", undefined, body),
  logout: (cookie?: string) => forward("/api/logout", "POST", cookie),
  dashboard: (cookie?: string) => forward("/api/dashboard", "GET", cookie),
  observations: (cookie?: string) => forward("/api/observations", "GET", cookie),
  forecast: (cookie?: string) => forward("/api/forecast", "GET", cookie),
  history: (limit: string | undefined, cookie?: string) =>
    forward(`/api/history${limit ? `?limit=${encodeURIComponent(limit)}` : ""}`, "GET", cookie),
  evaluations: (cookie?: string) => forward("/api/evaluations", "GET", cookie),
  predictions: (cookie?: string) => forward("/api/predictions", "GET", cookie),
  modelComparison: (cookie?: string) => forward("/api/model-comparison", "GET", cookie),
  multiStep: (cookie?: string) => forward("/api/multi-step", "GET", cookie),
  predict: (body: unknown, cookie?: string) =>
    forward("/api/predict", "POST", cookie, body),
  createForecast: (body: unknown, cookie?: string) =>
    forward("/api/forecast", "POST", cookie, body),
};
