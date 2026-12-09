// A sandboxed preload cannot load other files of the app, so the channel names are
// written out here as they are in main/index.mts.
import electron = require("electron");

import type { InvokeOutcome, Progress, ServerStatus, ShellApi } from "../api.mjs" with { "resolution-mode": "import" };

const { contextBridge, ipcRenderer } = electron;

const api: ShellApi = {
  invoke(method, params): Promise<InvokeOutcome> {
    return ipcRenderer.invoke("belljar:invoke", method, params);
  },
  onProgress(listener) {
    const forward = (_event: electron.IpcRendererEvent, progress: Progress): void => {
      listener(progress);
    };
    ipcRenderer.on("belljar:progress", forward);
    return () => {
      ipcRenderer.removeListener("belljar:progress", forward);
    };
  },
  onServerState(listener) {
    const forward = (_event: electron.IpcRendererEvent, status: ServerStatus): void => {
      listener(status);
    };
    ipcRenderer.on("belljar:server-state", forward);
    void ipcRenderer.invoke("belljar:server-state").then((status: ServerStatus) => {
      listener(status);
    });
    return () => {
      ipcRenderer.removeListener("belljar:server-state", forward);
    };
  },
};

contextBridge.exposeInMainWorld("belljar", api);
