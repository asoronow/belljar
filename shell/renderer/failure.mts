import type { Failure } from "../api.mjs";

/** The JSON-RPC code of a request the server refuses with a sentence written for the user. */
export const REFUSED_BY_SERVER = -32602;

/**
 * What a screen says of a request that came to nothing.
 *
 * @remarks A refusal of the server is a sentence it wrote for the user, and
 * so is what the shell says of a server that is not there. Any other error is
 * worded for a log, so `fallback` stands for it.
 */
export function failureSentence(error: Failure, fallback: string): string {
  const plain = error.kind === "unavailable" || (error.kind === "failed" && error.code === REFUSED_BY_SERVER);
  return plain && error.message.trim() !== "" ? error.message : fallback;
}
