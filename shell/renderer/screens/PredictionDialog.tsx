import { useEffect, useState, type ReactElement } from "react";

import { Banner, BannerNote, BannerSlot } from "../components/Banner.js";
import { Button } from "../components/Button.js";
import { Dialog } from "../components/Dialog.js";
import { Field } from "../components/Field.js";
import { predictRefusal, SPACING, spacingOf, spacingText } from "../positions-model.mjs";
import { usePositions } from "../stores/context.js";

const SPACING_TAKES = `${String(SPACING[0])} to ${String(SPACING[1])}, or empty for none`;

/** The props of {@link PredictionDialog}. */
export interface PredictionDialogProps {
  readonly open: boolean;
  /** Called when the dialog asks to be closed, and once it did what was asked of it. */
  onClose(): void;
}

/**
 * The dialog that predicts the sections not yet accepted from the accepted
 * ones, with the distance between sections the project states for it.
 */
export function PredictionDialog({ open, onClose }: PredictionDialogProps): ReactElement {
  const spacing = usePositions((state) => state.spacing);
  const refusal = usePositions((state) => (state.saved === null || state.now === null ? null : predictRefusal(state.saved, state.now)));
  const loaded = usePositions((state) => state.saved !== null);
  const saving = usePositions((state) => state.saving);
  const failure = usePositions((state) => state.failure);
  const saveSpacing = usePositions((state) => state.saveSpacing);
  const predict = usePositions((state) => state.predict);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const typed = spacingOf(text);
  const changed = typed !== undefined && typed !== spacing;

  useEffect(() => {
    if (open) {
      setText(spacingText(spacing));
    }
  }, [open, spacing]);

  const act = async (predicting: boolean): Promise<void> => {
    setBusy(true);
    const done = (typed === undefined || typed === spacing || (await saveSpacing(typed))) && (!predicting || (await predict()));
    setBusy(false);
    if (done) {
      onClose();
    }
  };

  return (
    <Dialog
      open={open}
      onClose={onClose}
      title="Prediction"
      actions={
        <>
          <Button variant="quiet" onPress={onClose}>
            Cancel
          </Button>
          <Button variant="quiet" disabled={!changed || busy} onPress={() => void act(false)}>
            Save
          </Button>
          <Button variant="primary" disabled={!loaded || refusal !== null || typed === undefined || busy || saving} onPress={() => void act(true)}>
            Predict the rest
          </Button>
        </>
      }
    >
      <BannerSlot>
        {failure !== null ? (
          <Banner kind="error" text={failure} />
        ) : typed === undefined ? (
          <Banner kind="warning" text={`Section spacing is ${SPACING_TAKES}`} />
        ) : refusal === null ? null : (
          <BannerNote>{refusal}</BannerNote>
        )}
      </BannerSlot>
      <Field label="Section spacing" kind="number" value={text} onChange={setText} unit="µm" unitHint={`, ${SPACING_TAKES}`} invalid={typed === undefined} />
    </Dialog>
  );
}
