import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const BACKEND_TARGET = "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/health": {
        target: BACKEND_TARGET,
        changeOrigin: true,
      },
      "/analyze": {
        target: BACKEND_TARGET,
        changeOrigin: true,
      },
      "/outputs": {
        target: BACKEND_TARGET,
        changeOrigin: true,
      },
      "/report": {
        target: BACKEND_TARGET,
        changeOrigin: true,
      },
    },
  },
});
