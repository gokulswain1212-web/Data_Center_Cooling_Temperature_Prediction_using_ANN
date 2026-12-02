import type { RequestHandler } from "express";
import type { Observation, PredictionRequest } from "../types/api";

const WINDOW_SIZE = 12;
const FEATURE_KEYS = ["inlet", "outlet", "power"] as const;
const MAX_HISTORY_ROWS = 4320;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function validTimestamp(value: unknown): value is string {
  if (typeof value !== "string" || !/^\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d(?:\.\d+)?$/.test(value)) {
    return false;
  }
  const parsed = new Date(`${value.replace(" ", "T")}Z`);
  const [date, time] = value.replace(" ", "T").split("T");
  const [year, month, day] = date.split("-").map(Number);
  const [hour, minute, second] = time.split(":").map((part) => Number.parseInt(part, 10));
  return Number.isFinite(parsed.getTime()) &&
    parsed.getUTCFullYear() === year &&
    parsed.getUTCMonth() + 1 === month &&
    parsed.getUTCDate() === day &&
    parsed.getUTCHours() === hour &&
    parsed.getUTCMinutes() === minute &&
    parsed.getUTCSeconds() === second;
}

function timestampMilliseconds(value: string): number {
  return Date.parse(`${value.replace(" ", "T")}Z`);
}

export const validateHistoryLimit: RequestHandler = (req, res, next) => {
  const queryValue = req.query.limit;
  if (queryValue === undefined) {
    next();
    return;
  }
  if (typeof queryValue !== "string" || !/^\d+$/.test(queryValue)) {
    res.status(400).json({ error: "'limit' must be a positive integer." });
    return;
  }
  const limit = Number(queryValue);
  if (limit < 1 || limit > MAX_HISTORY_ROWS) {
    res.status(400).json({ error: `'limit' must be between 1 and ${MAX_HISTORY_ROWS}.` });
    return;
  }
  next();
};

export const validateLogin: RequestHandler = (req, res, next) => {
  const body: unknown = req.body;
  if (
    !isRecord(body) ||
    Object.keys(body).length !== 2 ||
    typeof body.username !== "string" ||
    typeof body.password !== "string" ||
    body.username.length > 256 ||
    body.password.length > 1024
  ) {
    res.status(400).json({ error: "Login JSON must contain a username and password." });
    return;
  }
  next();
};

export const validatePrediction: RequestHandler = (req, res, next) => {
  const body: unknown = req.body;
  if (!isRecord(body) || !Array.isArray(body.observations)) {
    res.status(400).json({ error: "The observations field must be an array." });
    return;
  }
  if (body.observations.length !== WINDOW_SIZE) {
    res.status(400).json({ error: `Exactly ${WINDOW_SIZE} observations are required.` });
    return;
  }

  const parsed: Observation[] = [];
  for (const [index, raw] of body.observations.entries()) {
    if (!isRecord(raw)) {
      res.status(400).json({ error: `Observation ${index + 1} must be an object.` });
      return;
    }

    const keys = Object.keys(raw).sort();
    const expected = ["inlet", "outlet", "power", "timestamp"];
    if (keys.length !== expected.length || keys.some((key, keyIndex) => key !== expected[keyIndex])) {
      const missing = expected.filter((key) => !(key in raw));
      const unexpected = keys.filter((key) => !expected.includes(key));
      const detail = missing.length
        ? `Observation ${index + 1} is missing fields: ${missing.join(", ")}.`
        : `Observation ${index + 1} has unexpected fields: ${unexpected.join(", ")}.`;
      res.status(400).json({ error: detail });
      return;
    }
    if (!validTimestamp(raw.timestamp)) {
      res.status(400).json({ error: `Observation ${index + 1} timestamp must be a valid timezone-naive timestamp.` });
      return;
    }
    for (const feature of FEATURE_KEYS) {
      const value = raw[feature];
      if (typeof value !== "number" || !Number.isFinite(value)) {
        res.status(400).json({ error: `Observation ${index + 1} field '${feature}' must be numeric and finite.` });
        return;
      }
    }
    parsed.push(raw as unknown as Observation);
  }

  for (let index = 1; index < parsed.length; index += 1) {
    const before = timestampMilliseconds(parsed[index - 1].timestamp);
    const after = timestampMilliseconds(parsed[index].timestamp);
    if (after <= before) {
      res.status(400).json({ error: "Observation timestamps must be strictly chronological." });
      return;
    }
    if (after - before !== 10 * 60 * 1000) {
      res.status(400).json({ error: "Observation timestamps must be exactly 10 minutes apart." });
      return;
    }
  }

  req.body = { observations: parsed } satisfies PredictionRequest;
  next();
};
