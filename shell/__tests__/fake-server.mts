// A stand-in for the Python server, speaking the same frames. What it does out of the
// ordinary is chosen through FAKE_SERVER_* variables, so one script serves every test.
import { closeSync, existsSync } from "node:fs";
import { createInterface } from "node:readline";

const env = process.env;
const ignoresShutdown = env["FAKE_SERVER_IGNORE_SHUTDOWN"] === "1";
const isSilent = env["FAKE_SERVER_SILENT"] === "1";
let inputClosed = false;
const startMarker = env["FAKE_SERVER_NEEDS_FILE"];
const missing = new Set((env["FAKE_SERVER_MISSING"] ?? "").split(",").filter((name) => name !== ""));
const hasGpu = env["FAKE_SERVER_GPU"] === "1";
const fetchFails = env["FAKE_SERVER_FETCH_FAILS"] === "1";
const fetchStepMs = Number(env["FAKE_SERVER_FETCH_STEP_MS"] ?? "0");

if (startMarker !== undefined && !existsSync(startMarker)) {
  process.exit(1);
}
if (ignoresShutdown) {
  process.on("SIGTERM", () => undefined);
}

function send(frame: Record<string, unknown>): void {
  process.stdout.write(`${JSON.stringify(frame)}\n`);
}

function progress(id: unknown, current: number, total: number, message: string): void {
  send({
    jsonrpc: "2.0",
    method: "progress",
    params: { id, current, total, message, section: null, eta_seconds: null },
  });
}

function file(name: string, size: number, extra: Record<string, unknown> = {}): Record<string, unknown> {
  const here = !missing.has(name);
  return { name, state: here ? "verified" : "missing", size, size_on_disk: here ? size : null, ...extra };
}

function modelsStatus(): Record<string, unknown> {
  return { files: [file("sam_vit_b", 375_042_383), file("dinov2_vit_s14", 88_240_510)] };
}

function atlasStatus(): Record<string, unknown> {
  return {
    files: [
      file("annotation_10", 69_514_309, { cache_built: !missing.has("annotation_10") }),
      file("averaged_nissl_10", 479_037_095, { cache_built: !missing.has("averaged_nissl_10") }),
    ],
  };
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function fetchFiles(id: unknown, names: readonly string[], status: () => Record<string, unknown>): Promise<void> {
  const wanted = names.filter((name) => missing.has(name));
  for (const name of wanted) {
    for (let step = 0; step <= 4; step++) {
      progress(id, step * 25, 100, `Downloading ${name}`);
      await delay(fetchStepMs);
    }
    if (!fetchFails) {
      missing.delete(name);
    }
  }
  const errors = fetchFails ? wanted.map((name) => `${name} could not be downloaded`) : [];
  send({ jsonrpc: "2.0", id, result: { success: errors.length === 0, errors, ...status() } });
}

function answer(id: unknown, method: unknown, params: Record<string, unknown>): void {
  const result = (value: unknown): void => {
    send({ jsonrpc: "2.0", id, result: value });
  };
  switch (method) {
    case "ping":
      result("pong");
      break;
    case "models.status":
      result(modelsStatus());
      break;
    case "atlas.status":
      result(atlasStatus());
      break;
    case "system.status":
      result({
        gpu: { available: hasGpu, name: hasGpu ? "Test GPU" : null },
        disk: { path: "/data", free_bytes: 412e9 },
      });
      break;
    case "models.fetch":
      void fetchFiles(id, ["sam_vit_b", "dinov2_vit_s14"], modelsStatus);
      break;
    case "atlas.fetch":
      void fetchFiles(id, ["annotation_10", "averaged_nissl_10"], atlasStatus);
      break;
    case "test.echo":
      result(params);
      break;
    case "test.delayed":
      setTimeout(() => {
        result(params["value"]);
      }, Number(params["ms"]));
      break;
    case "test.fail":
      send({
        jsonrpc: "2.0",
        id,
        error: { code: -32602, message: "Invalid params for test.fail", data: "x: field required" },
      });
      break;
    case "test.progress":
      progress(id, 0, 2, "first");
      send({
        jsonrpc: "2.0",
        method: "progress",
        params: { id, current: 1, total: 2, message: "second", section: "s01", eta_seconds: 1.5 },
      });
      result("done");
      break;
    case "test.noise":
      process.stdout.write("this line is not JSON\n\n[1, 2]\n");
      process.stdout.write(`${JSON.stringify({ jsonrpc: "2.0", id: 999_999, result: "nobody asked" })}\n`);
      result("after the noise");
      break;
    case "test.split": {
      const line = `${JSON.stringify({ jsonrpc: "2.0", id, result: "é in two writes" })}\n`;
      const bytes = Buffer.from(line, "utf8");
      const cut = bytes.indexOf(0xc3) + 1;
      process.stdout.write(bytes.subarray(0, cut));
      setTimeout(() => process.stdout.write(bytes.subarray(cut)), 20);
      break;
    }
    case "test.close-input":
      inputClosed = true;
      setInterval(() => undefined, 1_000);
      lines.close();
      process.stdin.destroy();
      try {
        closeSync(0);
      } catch {
        // Destroying the stream had closed the descriptor already.
      }
      result("input closed");
      break;
    case "test.long":
      process.stdout.write("x".repeat(Number(params["length"])));
      setTimeout(() => {
        process.stdout.write("\n");
        result("after the long line");
      }, 50);
      break;
    case "test.crash":
      process.exit(3);
      break;
    case "test.hang":
      break;
    case "shutdown":
      process.stderr.write("shutdown received\n");
      if (!ignoresShutdown) {
        result(null);
        process.exit(0);
      }
      break;
    default:
      send({ jsonrpc: "2.0", id, error: { code: -32601, message: `Method not found: ${String(method)}` } });
  }
}

const lines = createInterface({ input: process.stdin });
lines.on("line", (line) => {
  const request: unknown = JSON.parse(line);
  if (isSilent || typeof request !== "object" || request === null) {
    return;
  }
  const { id, method, params } = Object.fromEntries(Object.entries(request));
  answer(id, method, typeof params === "object" && params !== null ? Object.fromEntries(Object.entries(params)) : {});
});
lines.on("close", () => {
  if (!ignoresShutdown && !inputClosed) {
    process.exit(0);
  }
});
if (ignoresShutdown) {
  setInterval(() => undefined, 1_000);
}
