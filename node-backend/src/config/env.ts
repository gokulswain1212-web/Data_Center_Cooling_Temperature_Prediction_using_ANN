import dotenv from "dotenv";

dotenv.config();

function positiveInteger(value: string | undefined, fallback: number, name: string): number {
  if (value === undefined || value.trim() === "") return fallback;
  const parsed = Number(value);
  if (!Number.isInteger(parsed) || parsed <= 0) {
    throw new Error(`${name} must be a positive integer.`);
  }
  return parsed;
}

const pythonApiUrl = process.env.PYTHON_API_URL ?? "http://127.0.0.1:8000";
if (!/^https?:\/\//i.test(pythonApiUrl)) {
  throw new Error("PYTHON_API_URL must use HTTP or HTTPS.");
}

export const config = {
  host: process.env.HOST ?? "127.0.0.1",
  port: positiveInteger(process.env.PORT, 3000, "PORT"),
  pythonApiUrl: pythonApiUrl.replace(/\/+$/, ""),
  pythonApiTimeoutMs: positiveInteger(
    process.env.PYTHON_API_TIMEOUT_MS,
    8000,
    "PYTHON_API_TIMEOUT_MS",
  ),
  corsOrigins: (process.env.CORS_ORIGIN ?? "http://localhost:5173,http://127.0.0.1:5173")
    .split(",")
    .map((origin) => origin.trim())
    .filter(Boolean),
};
