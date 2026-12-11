import { useEffect, useId, useRef, type ReactElement } from "react";

import { Button } from "../components/Button.js";
import { Icon } from "../components/Icon.js";
import { convertsLayers, editText, regionLabel } from "../label-edits-model.mjs";
import { editsDirty } from "../stores/label-edits-store.mjs";
import { useLabelEdits } from "./review-context.js";
import { ToggleButton } from "./ToggleButton.js";

/**
 * The tools that edit the labels of the section in the viewer, and the edits
 * made: an area is erased or given to a region, or the layers of the whole
 * section are given to their parents, and each edit can be taken away again
 * until the edits are saved.
 */
export function LabelEditBar(): ReactElement {
  const tool = useLabelEdits((state) => state.tool);
  const picking = useLabelEdits((state) => state.picking);
  const edits = useLabelEdits((state) => state.edits);
  const regions = useLabelEdits((state) => state.regions);
  const regionText = useLabelEdits((state) => state.regionText);
  const regionAsked = useLabelEdits((state) => state.regionAsked);
  const saving = useLabelEdits((state) => state.saving);
  const editable = useLabelEdits((state) => state.kept !== null && !state.saving);
  const dirty = useLabelEdits(editsDirty);
  const layers = useLabelEdits((state) => convertsLayers(state.edits));
  const toggleLayers = useLabelEdits((state) => state.toggleLayers);
  const choose = useLabelEdits((state) => state.choose);
  const togglePicking = useLabelEdits((state) => state.togglePicking);
  const nameRegion = useLabelEdits((state) => state.nameRegion);
  const remove = useLabelEdits((state) => state.remove);
  const undo = useLabelEdits((state) => state.undo);
  const revert = useLabelEdits((state) => state.revert);
  const choices = useId();
  const region = useRef<HTMLInputElement>(null);
  const answered = useRef(regionAsked);

  useEffect(() => {
    if (answered.current !== regionAsked) {
      answered.current = regionAsked;
      region.current?.focus();
    }
  }, [regionAsked]);

  return (
    <div className="stage__bar edit-bar" role="group" aria-label="Edit regions">
      <ToggleButton
        variant="quiet"
        pressed={tool === "erase"}
        disabled={!editable}
        onPress={() => {
          choose("erase");
        }}
      >
        Erase
      </ToggleButton>
      <ToggleButton
        variant="quiet"
        pressed={tool === "repaint"}
        disabled={!editable}
        onPress={() => {
          choose("repaint");
        }}
      >
        Repaint
      </ToggleButton>
      {tool !== "repaint" ? null : (
        <>
          <input
            type="search"
            className="edit-region"
            list={choices}
            aria-label="Region"
            placeholder="Region"
            ref={region}
            value={regionText}
            onChange={(event) => {
              nameRegion(event.target.value);
            }}
          />
          <ToggleButton variant="quiet" pressed={picking} onPress={togglePicking}>
            Pick
          </ToggleButton>
        </>
      )}
      <ToggleButton variant="quiet" pressed={layers} disabled={!editable} tip="Give every cortical layer of this section to its parent region" onPress={toggleLayers}>
        Layers to parents
      </ToggleButton>
      <datalist id={choices}>
        {regions.map((entry) => (
          <option key={entry.id} value={regionLabel(entry)} />
        ))}
      </datalist>
      <ol className="edit-list" aria-label="Edits">
        {edits.map((edit, index) => {
          const text = editText(edit, regions);
          return (
            // The edits have no name of their own: one is told from another by its place.
            <li key={index} className="edit-list__edit" data-kind={edit.kind}>
              <span>{text}</span>
              <button
                type="button"
                className="edit-list__remove"
                aria-label={`Remove ${text}, edit ${String(index + 1)}`}
                disabled={saving}
                onClick={() => {
                  remove(index);
                }}
              >
                <Icon name="cross" size={12} />
              </button>
            </li>
          );
        })}
      </ol>
      <Button variant="quiet" disabled={!editable || edits.length === 0} onPress={undo}>
        Undo
      </Button>
      {dirty ? (
        <Button variant="quiet" onPress={revert}>
          Revert
        </Button>
      ) : null}
    </div>
  );
}
