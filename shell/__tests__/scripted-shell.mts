import type { CallMethod, InvokeOutcome, JobProgress, Params, RunMethod, ServerStatus, ShellApi } from "../api.mjs";

/** One request of a scripted shell, which waits for the test to answer it. */
export interface Asked {
  readonly method: CallMethod | RunMethod;
  readonly params: Params | undefined;
  /** True once the run is asked to stop. */
  cancelled: boolean;
  answer(outcome: InvokeOutcome): void;
  /** Send a report of a run to its listeners; what is left out is zero, empty or null. */
  tell(progress: Partial<JobProgress>): void;
}

/** A shell that answers nothing itself, with the requests made of it. */
export interface ScriptedShell {
  readonly shell: ShellApi;
  /** The calls and the runs, in the order they are asked. */
  readonly asked: Asked[];
  /** Tell the listeners the state of the server. */
  server(status: ServerStatus): void;
}

/** The parts of an {@link answeringShell} a test supplies beyond its answers. */
export interface AnsweringOptions {
  /** Subscribe a run to the reports of its method. */
  onProgress?(method: RunMethod, listener: (progress: JobProgress) => void): () => void;
  /** Called when a run of a method is asked to stop. */
  onCancel?(method: RunMethod): void;
  onServerState?: ShellApi["onServerState"];
  onLog?: ShellApi["onLog"];
}

/** A shell whose calls and runs are answered by one function, the way a server answers both. */
export function answeringShell(
  answer: (method: CallMethod | RunMethod, params: Params | undefined) => Promise<InvokeOutcome>,
  options: AnsweringOptions = {},
): ShellApi {
  let runs = 0;
  return {
    invoke: (method, params) => answer(method, params),
    run: (method, params) => ({
      id: `run-${String(++runs)}`,
      done: answer(method, params),
      onProgress: (listener) => options.onProgress?.(method, listener) ?? (() => undefined),
      cancel() {
        options.onCancel?.(method);
      },
    }),
    onServerState: options.onServerState ?? (() => () => undefined),
    onLog: options.onLog ?? (() => () => undefined),
  };
}

/** A shell whose calls and runs wait to be answered by the test. */
export function scriptedShell(): ScriptedShell {
  const asked: Asked[] = [];
  const states = new Set<(status: ServerStatus) => void>();
  let runs = 0;

  function ask(method: CallMethod | RunMethod, params: Params | undefined, listeners: Set<(progress: JobProgress) => void>): { readonly entry: Asked; readonly done: Promise<InvokeOutcome> } {
    let answer: (outcome: InvokeOutcome) => void = () => undefined;
    const done = new Promise<InvokeOutcome>((resolve) => {
      answer = resolve;
    });
    const entry: Asked = {
      method,
      params,
      cancelled: false,
      answer,
      tell(progress) {
        for (const listener of listeners) {
          listener({ current: 0, total: 0, message: "", section: null, started: false, ...progress });
        }
      },
    };
    asked.push(entry);
    return { entry, done };
  }

  return {
    asked,
    server(status) {
      for (const listener of states) {
        listener(status);
      }
    },
    shell: {
      invoke: (method, params) => ask(method, params, new Set()).done,
      run(method, params) {
        const listeners = new Set<(progress: JobProgress) => void>();
        const { entry, done } = ask(method, params, listeners);
        return {
          id: `run-${String(++runs)}`,
          done,
          onProgress(listener) {
            listeners.add(listener);
            return () => {
              listeners.delete(listener);
            };
          },
          cancel() {
            entry.cancelled = true;
          },
        };
      },
      onServerState(listener) {
        states.add(listener);
        return () => {
          states.delete(listener);
        };
      },
      onLog: () => () => undefined,
    },
  };
}
