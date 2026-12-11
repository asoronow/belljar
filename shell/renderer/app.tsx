import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import type { ShellApi } from "../api.mjs";
import { App } from "./frame/App.js";
import { createLegacyScreens } from "./frame/legacy.mjs";
import { createAppStore } from "./stores/app-store.mjs";
import { StoresProvider, type Stores } from "./stores/context.js";
import { createJobsStore } from "./stores/jobs-store.mjs";
import { createPositionsStore } from "./stores/positions-store.mjs";
import { createProjectsStore } from "./stores/projects-store.mjs";
import { createSettingsStore } from "./stores/settings-store.mjs";
import { setStyleNonce } from "./style-nonce.mjs";
import { createTileKeeper } from "./tile-keeper.mjs";

declare global {
  interface Window {
    readonly belljar: ShellApi;
  }
}

setStyleNonce(document);
const root = document.getElementById("app");
if (root !== null) {
  // Order matters: the keeper starts its own builds through the store of the runs, and
  // every other run goes through the keeper, which holds those builds back while a step runs.
  const jobs = createJobsStore(window.belljar);
  const keeper = createTileKeeper({ ...window.belljar, run: (method, params) => jobs.getState().start(method, params) });
  const { shell } = keeper;
  const stores: Stores = {
    app: createAppStore(shell),
    projects: createProjectsStore(shell),
    settings: createSettingsStore(shell),
    jobs,
    positions: createPositionsStore(shell),
  };
  const legacy = createLegacyScreens(keeper, stores);
  createRoot(root).render(
    <StrictMode>
      <StoresProvider stores={stores}>
        <App legacy={legacy} keeper={keeper} />
      </StoresProvider>
    </StrictMode>,
  );
}
