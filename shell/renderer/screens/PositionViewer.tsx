import { useEffect, useRef, type ReactElement } from "react";

import type { ChannelSetting } from "../viewer-model.mjs";
import type { Viewer, ViewerSource } from "../viewer.mjs";

/** The props of {@link PositionViewer}. */
export interface PositionViewerProps {
  /** The accessible name of the image: the section it shows. */
  readonly label: string;
  /** The tiles to show, or null to show nothing. */
  readonly source: ViewerSource | null;
  /** One setting for each channel of the source, in order. */
  readonly channels: readonly ChannelSetting[];
  readonly hidden?: boolean;
}

/**
 * The image viewer inside a pane.
 *
 * @remarks The component owns the viewer: it is made when the component is
 * put in the page and destroyed when it is taken out. A source is shown anew
 * whenever the object given as `source` is another one.
 */
export function PositionViewer({ label, source, channels, hidden = false }: PositionViewerProps): ReactElement {
  const host = useRef<HTMLDivElement>(null);
  const viewer = useRef<Viewer | null>(null);
  const latest = useRef({ label, source, channels });
  latest.current = { label, source, channels };

  useEffect(() => {
    let mounted = true;
    // The library of the viewer reads the page as it is loaded, so it is loaded from here,
    // where there is one, and not with this module.
    void import("../viewer.mjs").then(({ createViewer }) => {
      if (!mounted) {
        return;
      }
      const made = createViewer({ label: latest.current.label });
      viewer.current = made;
      host.current?.append(made.element);
      made.setChannels(latest.current.channels);
      made.setSource(latest.current.source);
    });
    return () => {
      mounted = false;
      viewer.current?.destroy();
      viewer.current = null;
    };
  }, []);

  useEffect(() => {
    viewer.current?.setLabel(label);
  }, [label]);

  useEffect(() => {
    viewer.current?.setChannels(channels);
    viewer.current?.setSource(source);
  }, [source, channels]);

  return <div className="position-pane__viewer" ref={host} hidden={hidden} />;
}
