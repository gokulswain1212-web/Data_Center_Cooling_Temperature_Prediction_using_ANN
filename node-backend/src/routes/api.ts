import { Router } from "express";
import { apiController } from "../controllers/apiController";
import { requireDashboardSession } from "../middleware/auth";
import { validateHistoryLimit, validateLogin, validatePrediction } from "../middleware/validation";

export const apiRouter = Router();

apiRouter.get("/health", apiController.health);
apiRouter.post("/login", validateLogin, apiController.login);
apiRouter.post("/logout", apiController.logout);

apiRouter.get("/dashboard", requireDashboardSession, apiController.dashboard);
apiRouter.get("/observations", requireDashboardSession, apiController.observations);
apiRouter.get("/forecast", requireDashboardSession, apiController.forecast);
apiRouter.get("/history", requireDashboardSession, validateHistoryLimit, apiController.history);
apiRouter.get("/evaluations", requireDashboardSession, apiController.evaluations);
apiRouter.get("/predictions", requireDashboardSession, apiController.predictions);
apiRouter.get("/model-comparison", requireDashboardSession, apiController.modelComparison);
apiRouter.get("/multi-step", requireDashboardSession, apiController.multiStep);
apiRouter.post("/predict", requireDashboardSession, validatePrediction, apiController.predict);
apiRouter.post("/forecast", requireDashboardSession, validatePrediction, apiController.createForecast);
