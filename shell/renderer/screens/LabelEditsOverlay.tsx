import { useEffect, useState } from "react";

import { useViewer } from "../components/Viewer.js";
import { drawLabelEdits } from "../label-edits-canvas.mjs";
import { affineOnto } from "../viewer-model.mjs";
import { useLabelEdits, useReviewStores } from "./review-context.js";

const OVERLAY = "edits";

/**
 * The edits of the labels of a section, drawn over it in the viewer this is
 * a child of: the areas that are kept and the outline being drawn. Clicks on
 * the section add corners to the outline; Enter closes it and Escape lets go
 * of it.
 *
 * @remarks The component owns the canvas the edits are drawn in, and takes
 * it off the viewer when it is itself taken out.
 */
export function LabelEditsOverlay(): null {
  const viewer = useViewer();
  const { edits: store } = useReviewStores();
  const target = useLabelEdits((state) => state.target);
  const kept = useLabelEdits((state) => state.kept);
  const edits = useLabelEdits((state) => state.edits);
  const corners = useLabelEdits((state) => state.corners);
  const [canvas] = useState(() => document.createElement("canvas"));

  useEffect(() => {
    if (target === null || kept === null) {
      viewer.setOverlay(OVERLAY, null);
      return;
    }
    drawLabelEdits(canvas, kept.size, edits, corners);
    viewer.setOverlay(OVERLAY, {
      image: canvas,
      transform: affineOnto({ width: canvas.width, height: canvas.height }, { x: 0, y: 0, ...target.section }),
    });
  }, [viewer, canvas, target, kept, edits, corners]);

  useEffect(
    () => () => {
      viewer.setOverlay(OVERLAY, null);
    },
    [viewer],
  );

  useEffect(
    () =>
      viewer.onPointer((report) => {
        store.getState().pointer(report, viewer.view()?.scale ?? 1);
      }),
    [viewer, store],
  );

  useEffect(() => {
    function onKey(event: KeyboardEvent): void {
      const state = store.getState();
      if (state.target === null || state.tool === null || event.target instanceof HTMLInputElement) {
        return;
      }
      if (event.key === "Enter" && state.corners.length > 0) {
        event.preventDefault();
        state.close();
      } else if (event.key === "Escape") {
        state.escape();
      }
    }
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
    };
  }, [store]);

  return null;
}
