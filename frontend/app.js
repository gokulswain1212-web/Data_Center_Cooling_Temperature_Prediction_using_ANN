const state = {
  dashboard: null,
  observations: null,
  history: [],
  trendRange: 144,
  evaluations: null,
};

const svgNS = "http://www.w3.org/2000/svg";

function createSvg(width, height) {
  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("preserveAspectRatio", "none");
  return svg;
}

function node(name, attributes = {}) {
  const element = document.createElementNS(svgNS, name);
  Object.entries(attributes).forEach(([key, value]) => element.setAttribute(key, value));
  return element;
}

function text(svg, x, y, value, className = "axis-label", anchor = "start") {
  const element = node("text", {
    x, y, class: className,
    "text-anchor": anchor,
  });
  element.textContent = value;
  svg.appendChild(element);
  return element;
}

function linePath(values, xScale, yScale) {
  return values.map((value, index) => {
    const command = index === 0 ? "M" : "L";
    return `${command}${xScale(index).toFixed(2)},${yScale(value).toFixed(2)}`;
  }).join(" ");
}

function formatTemperature(value) {
  return `${Number(value).toFixed(2)} °C`;
}

function showToast(message) {
  const toast = document.getElementById("toast");
  toast.textContent = message;
  toast.classList.add("show");
  window.clearTimeout(showToast.timer);
  showToast.timer = window.setTimeout(() => toast.classList.remove("show"), 2200);
}

async function fetchJson(url, options = {}) {
  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort(), 10000);
  let response;
  try {
    response = await fetch(url, { ...options, signal: controller.signal });
  } catch (error) {
    if (error.name === "AbortError") {
      throw new Error(`Request timed out while loading ${url}.`);
    }
    throw new Error(`Could not reach the dashboard API for ${url}.`);
  } finally {
    window.clearTimeout(timeoutId);
  }
  if (!response.ok) {
    let message = `Request failed: ${response.status}`;
    try {
      const payload = await response.json();
      if (payload && typeof payload.error === "string") message = payload.error;
    } catch (error) {
      console.warn("The error response was not valid JSON.", error);
    }
    throw new Error(message);
  }
  try {
    return await response.json();
  } catch (error) {
    throw new Error(`The dashboard API returned invalid JSON for ${url}.`);
  }
}

async function loadDashboard() {
  try {
    state.dashboard = await fetchJson("/api/dashboard");
    document.getElementById("latest-date").textContent =
      new Date(state.dashboard.timestamp).toLocaleDateString("en-US", {
        month: "short", day: "2-digit", year: "numeric"
      });
    document.getElementById("latest-timestamp").textContent =
      new Date(state.dashboard.timestamp).toLocaleString();
    document.getElementById("inlet-value").textContent =
      formatTemperature(state.dashboard.inlet);
    document.getElementById("outlet-value").textContent =
      formatTemperature(state.dashboard.outlet);
    document.getElementById("power-value").textContent =
      `${Number(state.dashboard.power).toFixed(2)} W`;
    renderSensorMonitoring();
  } catch (error) {
    console.warn(error);
    showDashboardError(error.message);
  }
}

async function loadReports() {
  const [predictionRequest, evaluationRequest] = await Promise.allSettled([
    fetchJson("/api/predictions"),
    fetchJson("/api/evaluations"),
  ]);
  if (predictionRequest.status === "fulfilled") {
    state.predictions = predictionRequest.value;
    drawActualChart(state.predictions);
  } else {
    console.warn(predictionRequest.reason);
    document.getElementById("actual-chart").textContent =
      `ANN holdout series unavailable: ${predictionRequest.reason.message}`;
  }
  if (evaluationRequest.status === "fulfilled") {
    state.evaluations = evaluationRequest.value;
    drawModelChart(state.evaluations);
    drawHorizonTable(state.evaluations);
    updateEvaluationMeta(state.evaluations);
  } else {
    console.warn(evaluationRequest.reason);
    document.getElementById("evaluation-meta").textContent =
      `Evaluation metrics unavailable: ${evaluationRequest.reason.message}`;
    document.getElementById("model-chart").textContent =
      "Model comparison report is unavailable.";
    document.getElementById("horizon-chart").textContent =
      "Horizon evaluation report is unavailable.";
  }
}

async function loadObservations() {
  try {
    const result = await fetchJson("/api/observations");
    state.observations = result.observations;
    document.getElementById("sequence-status").textContent =
      `${state.observations.length} real observations, 10 minutes apart`;
    document.getElementById("sequence-timestamp").textContent =
      `Latest input: ${new Date(state.observations[state.observations.length - 1].timestamp).toLocaleString()}`;
  } catch (error) {
    console.warn(error);
    state.observations = null;
    showDashboardError(error.message);
    throw error;
  }
}

async function loadHistory() {
  try {
    const result = await fetchJson(`/api/history?limit=${state.trendRange}`);
    state.history = result.observations;
    drawTrendChart();
  } catch (error) {
    console.warn(error);
    showDashboardError(error.message);
  }
}

async function loadForecast() {
  if (!state.observations) return;
  const request = {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ observations: state.observations }),
  };
  const [result, annPrediction] = await Promise.all([
    fetchJson("/api/forecast", request),
    fetchJson("/api/predict", request),
  ]);
  state.annPrediction = annPrediction;
  document.getElementById("prediction-value").textContent =
    formatTemperature(annPrediction.predicted_outlet);
  document.getElementById("prediction-timestamp").textContent =
    `Forecast time: ${new Date(annPrediction.timestamp).toLocaleString()}`;
  updateForecastCards(result.forecasts, state.evaluations);
  updateRiskAssessment(annPrediction.risk);
  document.getElementById("model-status").textContent = "Ready";
  document.getElementById("model-status-icon").textContent = "✓";
  return annPrediction;
}

async function predictTemperature() {
  const button = document.getElementById("predict-button");
  document.getElementById("dashboard-error").hidden = true;
  button.disabled = true;
  button.innerHTML = "<span>◌</span>Predicting...";
  try {
    await Promise.all([loadDashboard(), loadObservations(), loadHistory()]);
    const prediction = await loadForecast();
    const inputTimestamp =
      state.observations[state.observations.length - 1].timestamp;
    showToast(
      `ANN prediction ${formatTemperature(prediction.predicted_outlet)} for ` +
      `${new Date(prediction.timestamp).toLocaleString()} using actual readings ` +
      `through ${new Date(inputTimestamp).toLocaleString()}.`
    );
  } catch (error) {
    showDashboardError(error.message);
    showToast("Forecast unavailable. Check the dashboard message.");
  } finally {
    button.disabled = false;
    button.innerHTML = "<span>▶</span>Forecast from Latest Observations";
  }
}

function showDashboardError(message) {
  const errorPanel = document.getElementById("dashboard-error");
  errorPanel.textContent = message;
  errorPanel.hidden = false;
  document.getElementById("model-status").textContent = "Unavailable";
  document.getElementById("model-status-icon").textContent = "!";
}

function drawTrendChart() {
  const container = document.getElementById("trend-chart");
  container.innerHTML = "";
  if (!state.history.length) {
    container.textContent = "No sensor history is available.";
    return;
  }

  const width = 760;
  const height = 160;
  const margin = { top: 8, right: 12, bottom: 24, left: 38 };
  const count = state.trendRange;
  const points = state.history.slice(-count);
  if (!points.length) return;

  const inlet = points.map(item => item.inlet);
  const outlet = points.map(item => item.outlet);
  const allValues = [...inlet, ...outlet];
  const min = Math.floor(Math.min(...allValues) - 2);
  const max = Math.ceil(Math.max(...allValues) + 2);
  const xScale = index => margin.left + (index / Math.max(points.length - 1, 1)) * (width - margin.left - margin.right);
  const yScale = value => margin.top + ((max - value) / (max - min)) * (height - margin.top - margin.bottom);

  const svg = createSvg(width, height);
  for (let index = 0; index <= 4; index += 1) {
    const yValue = max - ((max - min) / 4) * index;
    const y = yScale(yValue);
    svg.appendChild(node("line", { x1: margin.left, y1: y, x2: width - margin.right, y2: y, class: "grid-line" }));
    text(svg, margin.left - 7, y + 3, yValue.toFixed(0), "axis-label", "end");
  }

  const labelCount = Math.min(6, points.length);
  for (let index = 0; index < labelCount; index += 1) {
    const pointIndex = Math.round((index / Math.max(labelCount - 1, 1)) * (points.length - 1));
    const timestamp = new Date(points[pointIndex].timestamp);
    const label = timestamp.toLocaleDateString("en-US", { month: "short", day: "numeric" });
    text(svg, xScale(pointIndex), height - 7, label, "axis-label", index === 0 ? "start" : index === labelCount - 1 ? "end" : "middle");
  }

  const outletPath = linePath(outlet, xScale, yScale);
  const inletPath = linePath(inlet, xScale, yScale);
  svg.appendChild(node("path", { d: `${outletPath} L${xScale(outlet.length - 1)},${height - margin.bottom} L${xScale(0)},${height - margin.bottom} Z`, class: "area-outlet" }));
  svg.appendChild(node("path", { d: `${inletPath} L${xScale(inlet.length - 1)},${height - margin.bottom} L${xScale(0)},${height - margin.bottom} Z`, class: "area-inlet" }));
  svg.appendChild(node("path", { d: inletPath, class: "line-inlet" }));
  svg.appendChild(node("path", { d: outletPath, class: "line-outlet" }));
  container.appendChild(svg);
}

function drawActualChart(predictions) {
  const container = document.getElementById("actual-chart");
  container.innerHTML = "";
  const width = 760;
  const height = 118;
  const margin = { top: 8, right: 10, bottom: 22, left: 38 };
  const points = predictions.slice(-600);
  if (!points.length) {
    container.textContent = "No held-out ANN predictions are available.";
    return;
  }

  const actual = points.map(item => item.actual);
  const predicted = points.map(item => item.predicted);
  const allValues = [...actual, ...predicted];
  const min = Math.floor(Math.min(...allValues) - 2);
  const max = Math.ceil(Math.max(...allValues) + 2);
  const xScale = index => margin.left + (index / Math.max(points.length - 1, 1)) * (width - margin.left - margin.right);
  const yScale = value => margin.top + ((max - value) / (max - min)) * (height - margin.top - margin.bottom);
  const svg = createSvg(width, height);

  for (let index = 0; index <= 4; index += 1) {
    const yValue = max - ((max - min) / 4) * index;
    const y = yScale(yValue);
    svg.appendChild(node("line", { x1: margin.left, y1: y, x2: width - margin.right, y2: y, class: "grid-line" }));
    text(svg, margin.left - 7, y + 3, yValue.toFixed(0), "axis-label", "end");
  }
  svg.appendChild(node("path", { d: linePath(actual, xScale, yScale), class: "actual-line", stroke: "#42bde0" }));
  svg.appendChild(node("path", { d: linePath(predicted, xScale, yScale), class: "actual-line", stroke: "#eaaa33" }));

  const labelCount = Math.min(6, points.length);
  for (let index = 0; index < labelCount; index += 1) {
    const pointIndex = Math.round((index / Math.max(labelCount - 1, 1)) * (points.length - 1));
    const label = new Date(points[pointIndex].timestamp).toLocaleDateString("en-US", { month: "short", day: "numeric" });
    text(svg, xScale(pointIndex), height - 6, label, "axis-label", index === 0 ? "start" : index === labelCount - 1 ? "end" : "middle");
  }
  container.appendChild(svg);
}

function appendTable(container, headers, rows) {
  container.innerHTML = "";
  if (!rows.length) {
    container.textContent = "No evaluation metrics are available.";
    return;
  }
  const table = document.createElement("table");
  table.className = "metrics-table";
  const head = document.createElement("thead");
  const headerRow = document.createElement("tr");
  headers.forEach(label => {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = label;
    headerRow.appendChild(cell);
  });
  head.appendChild(headerRow);
  table.appendChild(head);

  const body = document.createElement("tbody");
  rows.forEach(row => {
    const tableRow = document.createElement("tr");
    row.forEach(value => {
      const cell = document.createElement("td");
      cell.textContent = value;
      tableRow.appendChild(cell);
    });
    body.appendChild(tableRow);
  });
  table.appendChild(body);
  container.appendChild(table);
}

function metricValue(value) {
  return Number(value).toFixed(4);
}

function drawModelChart(evaluations) {
  const container = document.getElementById("model-chart");
  const modelOrder = ["Linear Regression", "Random Forest", "ANN MLP"];
  const rows = [...evaluations.model_comparison]
    .sort((left, right) => modelOrder.indexOf(left.model) - modelOrder.indexOf(right.model))
    .map(row => [
      row.model,
      metricValue(row.mae),
      metricValue(row.rmse),
      metricValue(row.r2),
    ]);
  appendTable(container, ["Model", "MAE (°C)", "RMSE (°C)", "R²"], rows);
}

function drawHorizonTable(evaluations) {
  const rows = [...evaluations.multi_step]
    .sort((left, right) =>
      left.horizon_minutes - right.horizon_minutes ||
      left.model.localeCompare(right.model)
    )
    .map(row => [
      `${row.horizon_minutes} min`,
      row.model,
      metricValue(row.mae),
      metricValue(row.rmse),
      metricValue(row.r2),
    ]);
  appendTable(
    document.getElementById("horizon-chart"),
    ["Horizon", "Model", "MAE (°C)", "RMSE (°C)", "R²"],
    rows,
  );
}

function updateEvaluationMeta(evaluations) {
  const start = new Date(evaluations.test_period_start).toLocaleDateString();
  const end = new Date(evaluations.test_period_end).toLocaleDateString();
  document.getElementById("evaluation-meta").textContent =
    `${evaluations.evaluation_method} ${evaluations.fold_count} folds; ` +
    `test period ${start}–${end}. Target: ${evaluations.target}.`;
}

function renderSensorMonitoring() {
  if (!state.dashboard) return;
  const timestamp = new Date(state.dashboard.timestamp).toLocaleString();
  const rows = [
    ["Inlet temperature mean", `${formatTemperature(state.dashboard.inlet)}`, "Available"],
    ["Outlet temperature mean", `${formatTemperature(state.dashboard.outlet)}`, "Available"],
    ["Power consumption mean", `${Number(state.dashboard.power).toFixed(2)} W`, "Available"],
  ].map(row => [...row, timestamp]);
  appendTable(
    document.getElementById("sensor-monitoring"),
    ["Aggregated channel", "Latest reading", "Data status", "Observed at"],
    rows,
  );
}

function updateRiskAssessment(risk) {
  if (!risk) {
    document.getElementById("risk-reason").textContent =
      "The risk assessment is unavailable in the prediction response.";
    return;
  }
  document.getElementById("risk-observed").textContent =
    formatTemperature(risk.observed_outlet);
  document.getElementById("risk-predicted").textContent =
    formatTemperature(risk.predicted_outlet);
  const delta = Number(risk.temperature_difference);
  document.getElementById("risk-difference").textContent =
    `${delta >= 0 ? "+" : ""}${delta.toFixed(2)} °C`;
  const classification = document.getElementById("risk-class");
  classification.textContent = risk.classification;
  classification.className = `risk-badge ${risk.classification.toLowerCase()}`;
  document.getElementById("risk-reason").textContent = risk.reason;
  const thresholds = risk.thresholds;
  document.getElementById("risk-threshold-note").textContent = thresholds
    ? `Provisional limits only: warning ${thresholds.warning_c.toFixed(2)} °C; ` +
      `critical ${thresholds.critical_c.toFixed(2)} °C. Not a failure prediction.`
    : "No validated engineering limits are configured; classification is unclassified.";
}

function updateForecastCards(forecasts, evaluations) {
  [10, 30, 60].forEach(horizon => {
    const forecast = forecasts.find(item =>
      Number(item.horizon_minutes) === horizon
    );
    const element = document.getElementById(`forecast-${horizon}`);
    if (forecast) {
      element.textContent = formatTemperature(forecast.predicted_outlet);
      document.getElementById(`forecast-model-${horizon}`).textContent =
        `Available · ${forecast.model_name}`;
      document.getElementById(`forecast-ts-${horizon}`).textContent =
        new Date(forecast.timestamp).toLocaleString();
      const validation = evaluations && evaluations.multi_step.find(row =>
        row.horizon_minutes === horizon &&
        row.model === forecast.model_name
      );
      document.getElementById(`forecast-eval-${horizon}`).textContent = validation
        ? `Walk-forward MAE ${metricValue(validation.mae)} °C`
        : "Validation metrics unavailable";
    }
  });
}

document.querySelectorAll(".nav-item").forEach(button => {
  button.addEventListener("click", () => {
    document.querySelectorAll(".nav-item").forEach(item => item.classList.remove("active"));
    button.classList.add("active");
    const target = document.getElementById(button.dataset.target);
    if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
  });
});

document.querySelectorAll(".range-tabs button").forEach(button => {
  button.addEventListener("click", () => {
    document.querySelectorAll(".range-tabs button").forEach(item => item.classList.remove("active"));
    button.classList.add("active");
    state.trendRange = Number(button.dataset.range);
    loadHistory();
  });
});

document.getElementById("predict-button").addEventListener("click", predictTemperature);
document.getElementById("signout-button").addEventListener("click", async () => {
  const button = document.getElementById("signout-button");
  button.disabled = true;
  try {
    const response = await fetchJson("/api/logout", { method: "POST" });
    if (response.authenticated !== false) {
      throw new Error("The dashboard did not confirm sign-out.");
    }
    window.location.replace("/signin.html");
  } catch (error) {
    button.disabled = false;
    showDashboardError(`Sign-out failed: ${error.message}`);
  }
});

async function initialize() {
  try {
    await Promise.all([
      loadDashboard(),
      loadObservations(),
      loadReports(),
      loadHistory(),
    ]);
    await loadForecast();
  } catch (error) {
    console.warn(error);
    showDashboardError(error.message);
  } finally {
    document.getElementById("loading-state").hidden = true;
  }
}

initialize();
