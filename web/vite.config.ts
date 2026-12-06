import { createReadStream, existsSync } from "node:fs";
import type { IncomingMessage, ServerResponse } from "node:http";
import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import { defineConfig, type Plugin } from "vite";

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

// The built page may only load its own files. The dev server needs inline scripts for hot
// reloading, so the policy goes into the production build only.
const CONTENT_SECURITY_POLICY = [
  "default-src 'self'",
  "script-src 'self'",
  "style-src 'self'",
  "img-src 'self' data:",
  "connect-src 'self'",
  "object-src 'none'",
  "base-uri 'none'",
  "form-action 'none'",
].join("; ");

function contentSecurityPolicy(): Plugin {
  return {
    name: "trustlayer-content-security-policy",
    apply: "build",
    transformIndexHtml() {
      return [
        {
          tag: "meta",
          attrs: { "http-equiv": "Content-Security-Policy", content: CONTENT_SECURITY_POLICY },
          injectTo: "head-prepend",
        },
      ];
    },
  };
}

export default defineConfig({
  // Relative asset paths, so the build works in any folder of the site.
  base: "./",
  plugins: [react(), localResults(), contentSecurityPolicy()],
});
