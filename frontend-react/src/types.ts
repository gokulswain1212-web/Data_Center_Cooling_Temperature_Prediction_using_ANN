export interface Observation {
  timestamp: string;
  inlet: number;
  outlet: number;
  power: number;
}

export interface DashboardSnapshot {
  timestamp: string;
  inlet: number;
  outlet: number;
  power: number;
}

export interface Forecast {
  horizon_minutes: number;
  model_name: string;
  timestamp: string;
  predicted_outlet: number;
}

export interface RiskAssessment {
  classification: string;
  provisional: boolean;
  observed_outlet: number;
  predicted_outlet: number;
  temperature_difference: number;
  thresholds: { warning_c: number; critical_c: number } | null;
  reason: string;
}

export interface Prediction extends Forecast {
  risk?: RiskAssessment;
}

export interface HistoricalPrediction {
  timestamp: string;
  actual: number;
  predicted: number;
}

export interface ModelMetric {
  model: string;
  mae: number;
  rmse: number;
  r2: number;
}

export interface HorizonMetric extends ModelMetric {
  horizon_minutes: number;
}

export interface Evaluations {
  evaluation_method: string;
  fold_count: number;
  test_period_start: string;
  test_period_end: string;
  target: string;
  model_comparison: ModelMetric[];
  multi_step: HorizonMetric[];
}

export interface Health {
  status: string;
  sensor_data: string;
  ann_model: string;
  forecast_models: string;
}

export type PageId =
  | "overview"
  | "monitoring"
  | "prediction"
  | "history"
  | "performance";
