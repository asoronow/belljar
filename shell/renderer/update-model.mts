import { isRecord } from "./json.mjs";

export interface UpdateNotice {
  readonly text: string;
  readonly action: string;
}

/** What the window says of an update, or null while there is none to speak of. */
export function updateNotice(result: unknown): UpdateNotice | null {
  const state = isRecord(result) ? result["state"] : null;
  if (state === "ready") {
    return { text: "An update is ready", action: "Restart to update" };
  }
  if (state === "available") {
    return { text: "A new version is available", action: "Download" };
  }
  return null;
}

/** Said in place of the notice when an update was asked for while a job runs. */
export const AFTER_THE_JOB = "The update waits for the running job";
