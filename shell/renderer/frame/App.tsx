import { MotionConfig, motion } from "motion/react";
import { useEffect, useRef, type ReactElement } from "react";

import { AlignmentScreen } from "../screens/AlignmentScreen.js";
import { CreditsScreen } from "../screens/CreditsScreen.js";
import { GuideScreen } from "../screens/GuideScreen.js";
import { ProjectFormScreen } from "../screens/ProjectFormScreen.js";
import { PositionsScreen } from "../screens/PositionsScreen.js";
import { ProjectScreen } from "../screens/ProjectScreen.js";
import { ProjectsScreen } from "../screens/ProjectsScreen.js";
import { SectionScreen } from "../screens/SectionScreen.js";
import { SetupScreen } from "../screens/SetupScreen.js";
import { useApp } from "../stores/context.js";
import type { TileKeeper } from "../tile-keeper.mjs";
import { ErrorBoundary } from "./ErrorBoundary.js";
import { useHash } from "./hooks.mjs";
import type { LegacyScreens } from "./legacy.mjs";
import { LegacyScreen } from "./LegacyScreen.js";
import { Rail } from "./Rail.js";
import { TITLES, railEntryOf, viewKey, viewOf, type View } from "./routes.mjs";
import { NavigatedContext } from "./Screen.js";
import "./Frame.css";

/** How a view comes in: quickly, and the same for every view. */
const ENTER = { duration: 0.14, ease: "easeOut" } as const;

/** The props of {@link App}. */
export interface AppProps {
  /** The hand-written screens, hosted for the views no component draws. */
  readonly legacy: LegacyScreens;
  /** What sees that the sections of a project have images to show. */
  readonly keeper: TileKeeper;
}

function ViewOf({ view, hash, legacy, keeper, navigated }: AppProps & { readonly view: View; readonly hash: string; readonly navigated: boolean }): ReactElement {
  const hosted = legacy.of(view);
  if (hosted !== null) {
    return <LegacyScreen hosted={hosted} hash={hash} moveFocus={navigated} />;
  }
  switch (view.route) {
    case "new-project":
      return <ProjectFormScreen />;
    case "edit-project":
      return <ProjectFormScreen folder={view.folder} />;
    case "setup":
      return <SetupScreen />;
    case "guide":
      return <GuideScreen />;
    case "credits":
      return <CreditsScreen />;
    case "positions":
      return <PositionsScreen folder={view.folder} keeper={keeper} />;
    case "alignment":
      return <AlignmentScreen folder={view.folder} keeper={keeper} />;
    case "section":
      return <SectionScreen folder={view.folder} stem={view.stem} keeper={keeper} />;
    case "project":
      return <ProjectScreen folder={view.folder} keeper={keeper} />;
    default:
      return <ProjectsScreen />;
  }
}

/**
 * The window: the rail, and beside it the view the hash names.
 *
 * @remarks Only the view the app opened on gives way to Setup when something
 * is missing, and only once: the user is not taken from where they went since.
 */
export function App({ legacy, keeper }: AppProps): ReactElement {
  const hash = useHash();
  const view = viewOf(hash);
  const key = viewKey(view);
  const first = useRef(key);
  const navigated = useRef(false);
  if (first.current !== key) {
    navigated.current = true;
  }
  const setupNeeded = useApp((state) => state.setupNeeded);
  const setupKnown = useRef(false);

  useEffect(() => {
    document.title = `${TITLES[view.route]} · Belljar`;
  }, [key, view.route]);

  useEffect(() => {
    if (setupNeeded === null || setupKnown.current) {
      return;
    }
    setupKnown.current = true;
    if (setupNeeded && window.location.hash === "") {
      window.location.hash = "#setup";
    }
  }, [setupNeeded]);

  return (
    <MotionConfig reducedMotion="user">
      <Rail current={railEntryOf(view.route)} />
      <main className="main">
        <ErrorBoundary key={key}>
          <NavigatedContext.Provider value={navigated.current}>
            <motion.div className="view" key={key} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={ENTER}>
              <ViewOf view={view} hash={hash} legacy={legacy} keeper={keeper} navigated={navigated.current} />
            </motion.div>
          </NavigatedContext.Provider>
        </ErrorBoundary>
      </main>
    </MotionConfig>
  );
}
