import cors from "cors";
import express from "express";
import { config } from "./config/env";
import { errorHandler } from "./controllers/apiController";
import { apiRouter } from "./routes/api";

export const app = express();

app.disable("x-powered-by");
app.use(cors({
  origin(origin, callback) {
    if (!origin || config.corsOrigins.includes(origin)) {
      callback(null, true);
      return;
    }
    callback(new Error("Origin is not allowed by CORS."));
  },
  credentials: true,
}));
app.use(express.json({ limit: "64kb", strict: true }));
app.use((_req, res, next) => {
  res.setHeader("Cache-Control", "no-store");
  res.setHeader("X-Content-Type-Options", "nosniff");
  res.setHeader("Referrer-Policy", "no-referrer");
  next();
});
app.use("/api", apiRouter);
app.use((_req, res) => {
  res.status(404).json({ error: "Endpoint not found." });
});
app.use(errorHandler);
