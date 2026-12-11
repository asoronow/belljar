import { MotionConfig, motion } from "motion/react";
import { useEffect, useRef, type ReactElement } from "react";

import type { ConsoleTerminal } from "../console-terminal.mjs";
import { AlignmentScreen } from "../screens/AlignmentScreen.js";
import { ConsoleScreen } from "../screens/ConsoleScreen.js";
import { CreditsScreen } from "../screens/CreditsScreen.js";
import { DetectionsScreen } from "../screens/DetectionsScreen.js";
import { GuideScreen } from "../screens/GuideScreen.js";
import { LogScreen } from "../screens/LogScreen.js";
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
import { Rail } from "./Rail.js";
import { TITLES, railEntryOf, viewKey, viewOf, type View } from "./routes.mjs";
import { NavigatedContext } from "./Screen.js";
import "./Frame.css";

/** How a view comes in: quickly, and the same for every view. */
const ENTER = { duration: 0.14, ease: "easeOut" } as const;

/** The props of {@link App}. */
export interface AppProps {
  /** What sees that the sections of a project have images to show. */
  readonly keeper: TileKeeper;
  /** The terminal of the console, kept while the window is open. */
  readonly terminal: ConsoleTerminal;
}

function ViewOf({ view, keeper, terminal, before }: AppProps & { readonly view: View; readonly before: string }): ReactElement {
  switch (view.route) {
    case "log":
      return <LogScreen shell={keeper.shell} back={before} />;
    case "new-project":
      return <ProjectFormScreen />;
    case "edit-project":
      return <ProjectFormScreen folder={view.folder} />;
    case "setup":
      return <SetupScreen />;
    case "guide":
      return <GuideScreen />;
    case "console":
      return <ConsoleScreen terminal={terminal} />;
    case "credits":
      return <CreditsScreen />;
    case "positions":
      return <PositionsScreen folder={view.folder} keeper={keeper} />;
    case "alignment":
      return <AlignmentScreen folder={view.folder} keeper={keeper} />;
    case "detections":
      return <DetectionsScreen folder={view.folder} keeper={keeper} />;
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
export function App({ keeper, terminal }: AppProps): ReactElement {
  const hash = useHash();
  const view = viewOf(hash);
  const key = viewKey(view);
  const first = useRef(key);
  const navigated = useRef(false);
  if (first.current !== key) {
    navigated.current = true;
  }
  const before = useRef("#projects");
  if (view.route !== "log" && hash !== "") {
    before.current = hash;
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
              <ViewOf view={view} keeper={keeper} terminal={terminal} before={before.current} />
            </motion.div>
          </NavigatedContext.Provider>
        </ErrorBoundary>
      </main>
    </MotionConfig>
  );
}
