import { createAlignmentScreen } from "../alignment-screen.mjs";
import { createCreditsScreen } from "../credits-screen.mjs";
import { createGuideScreen } from "../guide-screen.mjs";
import { createNewProjectScreen } from "../new-project-screen.mjs";
import { createPositionsScreen } from "../positions-screen.mjs";
import { projectHash } from "../projects-model.mjs";
import { createSectionScreen } from "../section-screen.mjs";
import { createSetupScreen, type Screen } from "../setup-screen.mjs";
import type { Stores } from "../stores/context.js";
import type { TileKeeper } from "../tile-keeper.mjs";
import { viewOf, type View } from "./routes.mjs";
// The hand-written screens draw with the classes of these components without importing them.
import "../components/BackLink.css";
import "../components/Banner.css";
import "../components/Button.css";
import "../components/Field.css";
import "../components/FolderField.css";
import "../components/Icon.css";
import "../components/KeyLegend.css";
import "../components/Panel.css";
import "../components/RowDivider.css";
import "../components/SegmentedChoice.css";
import "../components/StatusMark.css";
import "../components/Viewer.css";
import "../screens/ImageList.css";
import "../screens/SectionMap.css";
import "./Screen.css";

/** A hand-written screen, with what points it at the view it is to show. */
export interface Hosted {
  readonly screen: Screen;
  /** Point the screen at the view; called each time before it is shown. */
  open(): void;
}

/** The hand-written screens of the window, each made once and kept. */
export interface LegacyScreens {
  /** The screen that shows a view; null for a view that is drawn by a component. */
  of(view: View): Hosted | null;
}

/**
 * Make the hand-written screens over the shell of the keeper, whose runs the
 * store of the runs keeps track of. Setup tells the store of the app what it
 * finds.
 */
export function createLegacyScreens(keeper: TileKeeper, stores: Stores): LegacyScreens {
  const jobs = keeper.shell;
  const section = createSectionScreen(jobs, keeper);
  const positions = createPositionsScreen(jobs, keeper);
  const alignment = createAlignmentScreen(jobs, keeper);
  const newProject = createNewProjectScreen(jobs, (folder) => {
    void keeper.keep(folder);
    // A creation the user walked away from does not pull them back: the list of
    // projects tells of it instead.
    if (viewOf(window.location.hash).route === "new-project") {
      window.location.hash = projectHash(folder);
    } else {
      stores.projects.getState().setCreated(folder);
      void stores.projects.getState().load();
    }
  });
  const editProject = createNewProjectScreen(
    jobs,
    (folder) => {
      window.location.hash = projectHash(folder);
    },
    true,
  );
  const setup = createSetupScreen(jobs, stores.settings, (mark, needed) => {
    stores.app.getState().setSetup(mark, needed);
  });
  const guide = createGuideScreen();
  const credits = createCreditsScreen();
  const nothing = (): void => undefined;

  stores.app.subscribe((state) => {
    newProject.setupNeeded(state.setupNeeded === true);
    editProject.setupNeeded(state.setupNeeded === true);
  });

  return {
    of(view) {
      switch (view.route) {
        case "projects":
        case "project":
          return null;
        case "new-project":
          return { screen: newProject, open: nothing };
        case "edit-project":
          return { screen: editProject, open: () => editProject.open(view.folder) };
        case "section":
          return { screen: section, open: () => section.open(view.folder, view.stem) };
        case "positions":
          return { screen: positions, open: () => positions.open(view.folder) };
        case "alignment":
          return { screen: alignment, open: () => alignment.open(view.folder) };
        case "setup":
          return { screen: setup, open: nothing };
        case "guide":
          return { screen: guide, open: nothing };
        case "credits":
          return { screen: credits, open: nothing };
      }
    },
  };
}
