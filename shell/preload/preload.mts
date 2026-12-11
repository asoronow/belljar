import { contextBridge, ipcRenderer, type IpcRendererEvent } from "electron";

import { CHANNELS, type InvokeOutcome, type Progress, type ShellApi, type StampedStatus } from "../api.mjs";

const api: ShellApi = {
  invoke(method, params): Promise<InvokeOutcome> {
    return ipcRenderer.invoke(CHANNELS.invoke, method, params);
  },
  onProgress(listener) {
    let subscribed = true;
    const forward = (_event: IpcRendererEvent, progress: Progress): void => {
      if (subscribed) {
        listener(progress);
      }
    };
    ipcRenderer.on(CHANNELS.progress, forward);
    return () => {
      subscribed = false;
      ipcRenderer.removeListener(CHANNELS.progress, forward);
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
};

contextBridge.exposeInMainWorld("belljar", api);
