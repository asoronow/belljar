import { createAlignmentScreen } from "../alignment-screen.mjs";
import { createPositionsScreen } from "../positions-screen.mjs";
import { createSectionScreen } from "../section-screen.mjs";
import type { Screen } from "../setup-screen.mjs";
import type { TileKeeper } from "../tile-keeper.mjs";
import type { View } from "./routes.mjs";
// The hand-written screens draw with the classes of these components without importing them.
import "../components/BackLink.css";
import "../components/Banner.css";
import "../components/Button.css";
import "../components/Field.css";
import "../components/FolderField.css";
import "../components/Icon.css";
import "../components/KeyLegend.css";
import "../components/Panel.css";
import "../components/SegmentedChoice.css";
import "../components/StatusMark.css";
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
 * store of the runs keeps track of.
 */
export function createLegacyScreens(keeper: TileKeeper): LegacyScreens {
  const jobs = keeper.shell;
  const section = createSectionScreen(jobs, keeper);
  const positions = createPositionsScreen(jobs, keeper);
  const alignment = createAlignmentScreen(jobs, keeper);
  return {
    of(view) {
      switch (view.route) {
        case "projects":
        case "project":
        case "new-project":
        case "edit-project":
        case "setup":
        case "guide":
        case "credits":
          return null;
        case "section":
          return { screen: section, open: () => section.open(view.folder, view.stem) };
        case "positions":
          return { screen: positions, open: () => positions.open(view.folder) };
        case "alignment":
          return { screen: alignment, open: () => alignment.open(view.folder) };
      }
    },
  };
}
