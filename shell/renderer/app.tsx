import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import type { WindowApi } from "../api.mjs";
import { createConsoleTerminal } from "./console-terminal.mjs";
import { App } from "./frame/App.js";
import { createAppStore } from "./stores/app-store.mjs";
import { StoresProvider, type Stores } from "./stores/context.js";
import { createJobsStore } from "./stores/jobs-store.mjs";
import { viewOf } from "./frame/routes.mjs";
import { projectHash } from "./projects-model.mjs";
import { createProjectFormStore } from "./stores/project-form-store.mjs";
import { createPositionsStore } from "./stores/positions-store.mjs";
import { createProjectsStore } from "./stores/projects-store.mjs";
import { createSettingsStore } from "./stores/settings-store.mjs";
import { createSetupStore, followSetup } from "./stores/setup-store.mjs";
import { createStepSettingsStore } from "./stores/step-settings-store.mjs";
import { setStyleNonce } from "./style-nonce.mjs";
import { createTileKeeper } from "./tile-keeper.mjs";

declare global {
  interface Window {
    readonly belljar: WindowApi;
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
  const app = createAppStore(shell);
  const projects = createProjectsStore(shell);
  const settings = createSettingsStore(shell);
  const setup = createSetupStore(shell, { loadSettings: () => settings.getState().load() });
  followSetup(setup, app.getState().setSetup);
  const stores: Stores = {
    app,
    projects,
    settings,
    jobs,
    setup,
    newProject: createProjectFormStore(shell, (folder) => {
      void keeper.keep(folder);
      // A creation the user walked away from does not pull them back: the list of
      // projects tells of it instead.
      if (viewOf(window.location.hash).route === "new-project") {
        window.location.hash = projectHash(folder);
      } else {
        projects.getState().setCreated(folder);
        void projects.getState().load();
      }
    }),
    editProject: createProjectFormStore(
      shell,
      (folder) => {
        window.location.hash = projectHash(folder);
      },
      true,
    ),
    positions: createPositionsStore(shell),
    stepSettings: createStepSettingsStore(shell),
  };
  const terminal = createConsoleTerminal(window.belljar.console, document);
  createRoot(root).render(
    <StrictMode>
      <StoresProvider stores={stores}>
        <App keeper={keeper} terminal={terminal} />
      </StoresProvider>
    </StrictMode>,
  );
}
