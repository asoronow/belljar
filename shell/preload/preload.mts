import { contextBridge, ipcRenderer, type IpcRendererEvent } from "electron";

import { CHANNELS, type InvokeOutcome, type JobProgress, type ProgressFrame, type StampedStatus, type Unsubscribe, type WindowApi } from "../api.mjs";

type ProgressListener = (progress: JobProgress) => void;

/** The listeners of each run that has not ended, by its token. */
const runs = new Map<string, Set<ProgressListener>>();

ipcRenderer.on(CHANNELS.progress, (_event: IpcRendererEvent, frame: ProgressFrame): void => {
  const { token, ...progress } = frame;
  for (const listener of runs.get(token) ?? []) {
    listener(progress);
  }
});

/** Pass on what the main process sends on a channel, until what is returned is called. */
function subscribe<Payload>(channel: string, listener: (payload: Payload) => void): Unsubscribe {
  const forward = (_event: IpcRendererEvent, payload: Payload): void => {
    listener(payload);
  };
  ipcRenderer.on(channel, forward);
  return () => {
    ipcRenderer.removeListener(channel, forward);
  };
}

const api: WindowApi = {
  invoke(method, params) {
    return ipcRenderer.invoke(CHANNELS.invoke, method, params);
  },
  run(method, params) {
    const id = crypto.randomUUID();
    const listeners = new Set<ProgressListener>();
    runs.set(id, listeners);
    const done: Promise<InvokeOutcome> = ipcRenderer.invoke(CHANNELS.run, id, method, params).finally(() => {
      runs.delete(id);
    });
    return {
      id,
      done,
      onProgress(listener) {
        listeners.add(listener);
        return () => {
          listeners.delete(listener);
        };
      },
      cancel() {
        void ipcRenderer.invoke(CHANNELS.cancel, id);
      },
    };
  },
  onServerState(listener) {
    let subscribed = true;
    let latest = -1;
    // The state asked for on subscribing can come back after a newer one was pushed;
    // only a state entered later than the last one passed on is passed on.
    const take = (stamped: StampedStatus): void => {
      if (subscribed && stamped.sequence > latest) {
        latest = stamped.sequence;
        listener(stamped.status);
      }
    };
    const forward = (_event: IpcRendererEvent, stamped: StampedStatus): void => {
      take(stamped);
    };
    ipcRenderer.on(CHANNELS.serverState, forward);
    void ipcRenderer.invoke(CHANNELS.serverState).then(take);
    return () => {
      subscribed = false;
      ipcRenderer.removeListener(CHANNELS.serverState, forward);
    };
  },
  onLog(listener) {
    const forward = (_event: IpcRendererEvent, answer: unknown): void => {
      listener(answer);
    };
    ipcRenderer.on(CHANNELS.log, forward);
    return () => {
      ipcRenderer.removeListener(CHANNELS.log, forward);
    };
  },
  console: {
    start: (size) => ipcRenderer.invoke(CHANNELS.consoleStart, size),
    write(data) {
      ipcRenderer.send(CHANNELS.consoleWrite, data);
    },
    resize(size) {
      ipcRenderer.send(CHANNELS.consoleResize, size);
    },
    restart: (size) => ipcRenderer.invoke(CHANNELS.consoleRestart, size),
    onData: (listener) => subscribe<string>(CHANNELS.consoleData, listener),
    onExit: (listener) => subscribe<null>(CHANNELS.consoleExit, () => {
      listener();
    }),
  },
};

contextBridge.exposeInMainWorld("belljar", api);
