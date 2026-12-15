import { createReadStream, existsSync } from "node:fs";
import type { IncomingMessage, ServerResponse } from "node:http";
import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import { defineConfig, loadEnv, type Plugin } from "vite";

// The live demo service the Attack Lab and the Connect page call. A build calls it, or the
// address in VITE_DEMO_API. The dev server calls itself instead, and passes /api and
// /healthz on to a demo service running locally (`make demo`), unless VITE_DEMO_API is set.
const LIVE_API = "https://trustlayer-demo.onrender.com";
const LOCAL_API = "http://127.0.0.1:8000";

// The published site keeps the viewer in its replay/ folder, next to ../results.json, so the
// app fetches "../results.json". A local server puts the app at the root, where that address
// becomes /results.json, so serve the file `make eval` writes there.
const RESULTS = fileURLToPath(new URL("../results/results.json", import.meta.url));

function sendResults(req: IncomingMessage, res: ServerResponse, next: () => void): void {
  if (req.url?.split("?")[0] !== "/results.json") {
    next();
    return;
  }
  if (!existsSync(RESULTS)) {
    res.statusCode = 404;
    res.setHeader("Content-Type", "text/plain; charset=utf-8");
    res.end("results/results.json is missing. Run `make eval` first.");
    return;
  }
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  createReadStream(RESULTS).pipe(res);
}

function localResults(): Plugin {
  return {
    name: "trustlayer-local-results",
    configureServer(server) {
      server.middlewares.use(sendResults);
    },
    configurePreviewServer(server) {
      server.middlewares.use(sendResults);
    },
  };
}

// The built page may only load its own files, and talk only to itself and the demo service.
// The dev server needs inline scripts for hot reloading, so the policy goes into the
// production build only.
function contentSecurityPolicy(api: string): string {
  const service = api ? ` ${new URL(api).origin}` : "";
  return [
    "default-src 'self'",
    "script-src 'self'",
    "style-src 'self'",
    "img-src 'self' data:",
    `connect-src 'self'${service}`,
    "object-src 'none'",
    "base-uri 'none'",
    "form-action 'none'",
  ].join("; ");
}

function securityPolicy(api: string): Plugin {
  return {
    name: "trustlayer-content-security-policy",
    apply: "build",
    transformIndexHtml() {
      return [
        {
          tag: "meta",
          attrs: { "http-equiv": "Content-Security-Policy", content: contentSecurityPolicy(api) },
          injectTo: "head-prepend",
        },
      ];
    },
  };
}

export default defineConfig(({ command, mode }) => {
  const configured = loadEnv(mode, process.cwd(), "VITE_").VITE_DEMO_API?.replace(/\/+$/, "");
  const api = configured || (command === "build" ? LIVE_API : "");
  const proxy: Record<string, string> = api ? {} : { "/api": LOCAL_API, "/healthz": LOCAL_API };
  return {
    // Relative asset paths, so the build works in any folder of the site.
    base: "./",
    define: { __DEMO_API__: JSON.stringify(api) },
    plugins: [react(), localResults(), securityPolicy(api)],
    server: { proxy },
  };
});
