// A sandboxed preload cannot load other files of the app, so the channel names are
// written out here as they are in CHANNELS of api.mts.
import electron = require("electron");

import type { InvokeOutcome, Progress, ShellApi, StampedStatus } from "../api.mjs" with { "resolution-mode": "import" };

const { contextBridge, ipcRenderer } = electron;

const api: ShellApi = {
  invoke(method, params): Promise<InvokeOutcome> {
    return ipcRenderer.invoke("belljar:invoke", method, params);
  },
  onProgress(listener) {
    let subscribed = true;
    const forward = (_event: electron.IpcRendererEvent, progress: Progress): void => {
      if (subscribed) {
        listener(progress);
      }
    };
    ipcRenderer.on("belljar:progress", forward);
    return () => {
      subscribed = false;
      ipcRenderer.removeListener("belljar:progress", forward);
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
    const forward = (_event: electron.IpcRendererEvent, stamped: StampedStatus): void => {
      take(stamped);
    };
    ipcRenderer.on("belljar:server-state", forward);
    void ipcRenderer.invoke("belljar:server-state").then(take);
    return () => {
      subscribed = false;
      ipcRenderer.removeListener("belljar:server-state", forward);
    };
  },
};

contextBridge.exposeInMainWorld("belljar", api);
