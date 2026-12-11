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

/** No view is drawn by a hand-written screen. */
export function createLegacyScreens(_keeper: TileKeeper): LegacyScreens {
  return { of: () => null };
}
