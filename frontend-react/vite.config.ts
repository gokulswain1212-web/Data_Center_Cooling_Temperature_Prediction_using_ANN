import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, ".", "");
  const configuredApi = env.VITE_API_URL || "http://127.0.0.1:3000/api";
  const proxyTarget = configuredApi.replace(/\/api\/?$/, "") || "http://127.0.0.1:3000";

  return {
    plugins: [react()],
    server: {
      proxy: {
        "/api": {
          target: proxyTarget,
          changeOrigin: true,
        },
      },
    },
  };
});
