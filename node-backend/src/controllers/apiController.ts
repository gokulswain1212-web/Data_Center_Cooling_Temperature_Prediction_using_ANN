import type { ErrorRequestHandler, RequestHandler } from "express";
import type { ApiRequest } from "../types/api";
import { PythonApiError, type UpstreamResult } from "../services/pythonApi";
import { pythonApi } from "../services/pythonApi";

type UpstreamCall = (req: ApiRequest) => Promise<UpstreamResult>;

function proxy(call: UpstreamCall): RequestHandler {
  return async (req, res, next) => {
    try {
      const result = await call(req as ApiRequest);
      if (result.setCookie?.length) {
        res.setHeader("Set-Cookie", result.setCookie);
      }
      res.status(result.status).json(result.data);
    } catch (error) {
      next(error);
    }
  };
}

export const apiController = {
  health: proxy(() => pythonApi.health()),
  login: proxy((req) => pythonApi.login(req.body)),
  logout: proxy((req) => pythonApi.logout(req.dashboardCookie)),
  dashboard: proxy((req) => pythonApi.dashboard(req.dashboardCookie)),
  observations: proxy((req) => pythonApi.observations(req.dashboardCookie)),
  forecast: proxy((req) => pythonApi.forecast(req.dashboardCookie)),
  history: proxy((req) => pythonApi.history(req.query.limit as string | undefined, req.dashboardCookie)),
  evaluations: proxy((req) => pythonApi.evaluations(req.dashboardCookie)),
  predictions: proxy((req) => pythonApi.predictions(req.dashboardCookie)),
  modelComparison: proxy((req) => pythonApi.modelComparison(req.dashboardCookie)),
  multiStep: proxy((req) => pythonApi.multiStep(req.dashboardCookie)),
  predict: proxy((req) => pythonApi.predict(req.body, req.dashboardCookie)),
  createForecast: proxy((req) => pythonApi.createForecast(req.body, req.dashboardCookie)),
};

export const errorHandler: ErrorRequestHandler = (error, _req, res, _next) => {
  if (error instanceof PythonApiError) {
    res.status(error.status).json(error.data);
    return;
  }
  const status = (error as { status?: unknown; statusCode?: unknown }).status ??
    (error as { statusCode?: unknown }).statusCode;
  if (status === 400) {
    res.status(400).json({ error: "Request body must contain valid JSON." });
    return;
  }
  if (status === 413) {
    res.status(413).json({ error: "The JSON request body is too large." });
    return;
  }
  if (error instanceof Error && error.message === "Origin is not allowed by CORS.") {
    res.status(403).json({ error: "Origin is not allowed by CORS." });
    return;
  }
  console.error("Unexpected Node API error:", error);
  res.status(500).json({ error: "An unexpected server error occurred." });
};
