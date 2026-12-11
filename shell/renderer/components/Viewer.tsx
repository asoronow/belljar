import { createContext, useContext, useEffect, useRef, useState, type ReactElement, type ReactNode } from "react";

import type { ChannelSetting, View } from "../viewer-model.mjs";
import type { Overlay, PointerReport, TilesReport, Viewer, ViewerSource } from "../viewer.mjs";
import "./Viewer.css";

const ViewerContext = createContext<Viewer | null>(null);

/** The props of {@link ViewerPane}. */
export interface ViewerPaneProps {
  /** The accessible name of the image: the name of the section it shows. */
  readonly label: string;
  /** The tiles to show, or null for none. The view is kept between sections of one size. */
  readonly source: ViewerSource | null;
  /** One setting for each channel of the section, in order. */
  readonly channels: readonly ChannelSetting[];
  /** Told where the view is each time it has moved. */
  readonly onView?: (view: View) => void;
  /** Told where the pointer is over the section, and of its presses. */
  readonly onPointer?: (report: PointerReport) => void;
  /** Told how the loading of the tiles stands. */
  readonly onTiles?: (report: TilesReport) => void;
  /** What is laid over the section or follows its viewer; it reaches the viewer with {@link useViewer}. */
  readonly children?: ReactNode;
}

/**
 * The image viewer of a section, with its zoom controls.
 *
 * @remarks The component owns the viewer: it is made when the component is
 * put in the page and destroyed when it is taken out. Its children are drawn
 * once it is there.
 */
export function ViewerPane({ label, source, channels, onView, onPointer, onTiles, children }: ViewerPaneProps): ReactElement {
  const host = useRef<HTMLDivElement>(null);
  const [viewer, setViewer] = useState<Viewer | null>(null);

  useEffect(() => {
    let made: Viewer | null = null;
    let gone = false;
    // The library reads the page as it is loaded, so it is loaded when a viewer is first put in one.
    void import("../viewer.mjs").then(({ createViewer }) => {
      if (!gone) {
        made = createViewer({ label: "Section" });
        host.current?.replaceChildren(made.element);
        setViewer(made);
      }
    });
    return () => {
      gone = true;
      made?.destroy();
      made?.element.remove();
      setViewer(null);
    };
  }, []);

  useEffect(() => {
    viewer?.setLabel(label);
  }, [viewer, label]);
  // The channels are set before the source, and the viewer shows the two together.
  useEffect(() => {
    viewer?.setChannels(channels);
  }, [viewer, channels]);
  useEffect(() => {
    viewer?.setSource(source);
  }, [viewer, source]);
  // The listeners may be made anew at each drawing; the viewer is subscribed to once.
  const told = useRef({ onView, onPointer, onTiles });
  useEffect(() => {
    told.current = { onView, onPointer, onTiles };
  }, [onView, onPointer, onTiles]);
  useEffect(() => {
    if (viewer === null) {
      return undefined;
    }
    const stops = [
      viewer.onView((view) => told.current.onView?.(view)),
      viewer.onPointer((report) => told.current.onPointer?.(report)),
      viewer.onTiles((report) => told.current.onTiles?.(report)),
    ];
    return () => {
      for (const stop of stops) {
        stop();
      }
    };
  }, [viewer]);

  return (
    <div className="viewer-host" ref={host}>
      {viewer === null ? null : <ViewerContext.Provider value={viewer}>{children}</ViewerContext.Provider>}
    </div>
  );
}

/**
 * The viewer a component is drawn under.
 *
 * @throws When the component is not a child of a {@link ViewerPane}.
 */
export function useViewer(): Viewer {
  const viewer = useContext(ViewerContext);
  if (viewer === null) {
    throw new Error("The viewer is read under a ViewerPane");
  }
  return viewer;
}

/** The props of {@link ViewerOverlay}. */
export interface ViewerOverlayProps extends Overlay {
  /** What tells this overlay from the others of the viewer. */
  readonly name: string;
}

/** An image laid over the section of the {@link ViewerPane} it is a child of, for as long as it is drawn. */
export function ViewerOverlay({ name, image, transform, opacity, smooth }: ViewerOverlayProps): null {
  const viewer = useViewer();
  useEffect(() => {
    viewer.setOverlay(name, { image, transform, ...(opacity === undefined ? {} : { opacity }), ...(smooth === undefined ? {} : { smooth }) });
    return () => {
      viewer.setOverlay(name, null);
    };
  }, [viewer, name, image, transform, opacity, smooth]);
  return null;
}
