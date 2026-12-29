// The local server exposes saved run data through a read-only reader.
import { execFile } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";
const repo = fileURLToPath(new URL("../../", import.meta.url));
export function runApi(url, res) {
  const query = Object.fromEntries(url.searchParams);
  const action = url.pathname === "/api/runs" ? "list" : "detail";
  execFile(
    path.join(repo, ".venv/bin/python"),
    ["-m", "webviz.run_browser", action, JSON.stringify(query)],
    { cwd: repo, maxBuffer: 64 * 1024 * 1024 },
    (err, out, detail) => {
      res.writeHead(err ? 422 : 200, {
        "Content-Type": "application/json",
        "Cache-Control": "no-store",
      });
      res.end(
        err
          ? JSON.stringify({
              error:
                detail.trim().split("\n").pop() || "Could not read this run.",
            })
          : out,
      );
    },
  );
}
