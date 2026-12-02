import type { Request } from "express";

export interface Observation {
  timestamp: string;
  inlet: number;
  outlet: number;
  power: number;
}

export interface PredictionRequest {
  observations: Observation[];
}

export interface ApiRequest extends Request {
  dashboardCookie?: string;
}

export interface ApiErrorBody {
  error: string;
}
