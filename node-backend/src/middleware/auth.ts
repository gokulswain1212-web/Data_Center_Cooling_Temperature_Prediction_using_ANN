import type { RequestHandler } from "express";

const SESSION_COOKIE = "dashboard_session";

export const requireDashboardSession: RequestHandler = (req, res, next) => {
  const cookieHeader = req.header("cookie") ?? "";
  const sessionCookie = cookieHeader
    .split(";")
    .map((cookie) => cookie.trim())
    .find((cookie) => cookie.startsWith(`${SESSION_COOKIE}=`));

  if (!sessionCookie || sessionCookie.slice(SESSION_COOKIE.length + 1).length === 0) {
    res.status(401).json({ error: "Sign in is required." });
    return;
  }

  (req as typeof req & { dashboardCookie: string }).dashboardCookie = sessionCookie;
  next();
};
