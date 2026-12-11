import { createContext, useContext, type ReactElement, type ReactNode } from "react";
import { useStore } from "zustand";

import type { AppState, AppStore } from "./app-store.mjs";
import type { JobsState, JobsStore } from "./jobs-store.mjs";
import type { MaskState } from "./mask-store.mjs";
import type { ProjectFormState, ProjectFormStore } from "./project-form-store.mjs";
import type { PositionsState, PositionsStore } from "./positions-store.mjs";
import type { ProjectsState, ProjectsStore } from "./projects-store.mjs";
import type { SettingsState, SettingsStore } from "./settings-store.mjs";
import type { SetupStore, SetupStoreState } from "./setup-store.mjs";
import type { StepSettingsState, StepSettingsStore } from "./step-settings-store.mjs";

/** The stores of the window, one for each concern. */
export interface Stores {
  readonly app: AppStore;
  readonly projects: ProjectsStore;
  readonly settings: SettingsStore;
  readonly jobs: JobsStore;
  readonly setup: SetupStore;
  /** The form a project is made or imported with. */
  readonly newProject: ProjectFormStore;
  /** The form a project that is there is changed with. */
  readonly editProject: ProjectFormStore;
  readonly positions: PositionsStore;
  /** The settings of a step of a project, while their dialog is open. */
  readonly stepSettings: StepSettingsStore;
}

const StoresContext = createContext<Stores | null>(null);

/** The props of {@link StoresProvider}. */
export interface StoresProviderProps {
  readonly stores: Stores;
  readonly children: ReactNode;
}

/** Hand the stores to every component under it. */
export function StoresProvider({ stores, children }: StoresProviderProps): ReactElement {
  return <StoresContext.Provider value={stores}>{children}</StoresContext.Provider>;
}

/** The stores themselves, for what reads one outside a drawing. */
export function useStores(): Stores {
  const stores = useContext(StoresContext);
  if (stores === null) {
    throw new Error("The stores are read under a StoresProvider");
  }
  return stores;
}

/** Read from the state of the app; the component is drawn again when what the selector picks changes. */
export function useApp<Picked>(selector: (state: AppState) => Picked): Picked {
  return useStore(useStores().app, selector);
}

/** Read from the projects; the component is drawn again when what the selector picks changes. */
export function useProjects<Picked>(selector: (state: ProjectsState) => Picked): Picked {
  return useStore(useStores().projects, selector);
}

/** Read from the settings; the component is drawn again when what the selector picks changes. */
export function useSettings<Picked>(selector: (state: SettingsState) => Picked): Picked {
  return useStore(useStores().settings, selector);
}

/** Read from the runs; the component is drawn again when what the selector picks changes. */
export function useJobs<Picked>(selector: (state: JobsState) => Picked): Picked {
  return useStore(useStores().jobs, selector);
}

/** Read from the setup of the app; the component is drawn again when what the selector picks changes. */
export function useSetup<Picked>(selector: (state: SetupStoreState) => Picked): Picked {
  return useStore(useStores().setup, selector);
}

/**
 * Read from a project form, the one that edits a project or the one that
 * makes one; the component is drawn again when what the selector picks changes.
 */
export function useProjectForm<Picked>(editing: boolean, selector: (state: ProjectFormState) => Picked): Picked {
  const stores = useStores();
  return useStore(editing ? stores.editProject : stores.newProject, selector);
}

/** Read from the review of positions; the component is drawn again when what the selector picks changes. */
export function usePositions<Picked>(selector: (state: PositionsState) => Picked): Picked {
  return useStore(useStores().positions, selector);
}

/** Read from the masks of the review of positions; the component is drawn again when what the selector picks changes. */
export function useMask<Picked>(selector: (state: MaskState) => Picked): Picked {
  return useStore(useStores().positions.mask, selector);
}

/** Read from the step settings dialog; the component is drawn again when what the selector picks changes. */
export function useStepSettings<Picked>(selector: (state: StepSettingsState) => Picked): Picked {
  return useStore(useStores().stepSettings, selector);
}
