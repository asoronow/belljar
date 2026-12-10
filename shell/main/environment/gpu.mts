import { run } from "./run.mjs";

const LISTING_TIME_LIMIT_MS = 10_000;

/**
 * Whether the machine has an NVIDIA GPU its driver can list. Only Windows
 * and Linux are asked: the wheels for such a GPU are published for them alone.
 */
export async function hasNvidia(platform: string, env: NodeJS.ProcessEnv, command = "nvidia-smi"): Promise<boolean> {
  if (platform !== "win32" && platform !== "linux") {
    return false;
  }
  const listed = await run(command, ["-L"], { env, timeoutMs: LISTING_TIME_LIMIT_MS });
  return listed.status === 0 && /GPU \d+:/.test(listed.tail);
}
