import { useId, type ReactElement } from "react";

import { Banner, BannerNote, BannerSlot } from "../components/Banner.js";
import { Button } from "../components/Button.js";
import { Checkbox } from "../components/Checkbox.js";
import { Dialog } from "../components/Dialog.js";
import { Field } from "../components/Field.js";
import { FolderField } from "../components/FolderField.js";
import { SegmentedChoice } from "../components/SegmentedChoice.js";
import { redoText } from "../new-project-model.mjs";
import {
  DETECT_NUMBERS,
  MODEL_CHOICES,
  RULE_CHOICES,
  SETTINGS_TITLES,
  SHARPEN_NUMBERS,
  settingsParams,
  settingsProblem,
  thresholdSpec,
  type NumberSpec,
  type SettingsProblem,
  type StepForms,
} from "../step-settings-model.mjs";
import { useStepSettings } from "../stores/context.js";
import "./StepSettingsDialog.css";

interface NumberProps {
  readonly spec: NumberSpec;
  readonly value: string;
  readonly problem: SettingsProblem | null;
  onChange(value: string): void;
}

function NumberField({ spec, value, problem, onChange }: NumberProps): ReactElement {
  return (
    <Field
      label={spec.label}
      kind="number"
      value={value}
      onChange={onChange}
      invalid={problem?.key === spec.key}
      {...(spec.unit === undefined ? {} : { unit: spec.unit, unitHint: `, ${spec.takes}` })}
    />
  );
}

interface StepFieldsProps {
  readonly forms: StepForms;
  readonly problem: SettingsProblem | null;
}

function SharpenFields({ forms, problem }: StepFieldsProps): ReactElement {
  const change = useStepSettings((state) => state.change);
  const form = forms.sharpen;
  return (
    <>
      <Checkbox
        label="Equalization"
        checked={form.equalize}
        onChange={(equalize) => {
          change("sharpen", { equalize });
        }}
      />
      <div className="field-pair">
        {SHARPEN_NUMBERS.map((spec) => (
          <NumberField
            key={spec.key}
            spec={spec}
            value={form[spec.key]}
            problem={problem}
            onChange={(value) => {
              change("sharpen", { [spec.key]: value });
            }}
          />
        ))}
      </div>
    </>
  );
}

function DetectFields({ forms, problem }: StepFieldsProps): ReactElement {
  const change = useStepSettings((state) => state.change);
  const chooseModel = useStepSettings((state) => state.chooseModel);
  const model = useId();
  const form = forms.detect;
  return (
    <>
      <div className="field">
        <span className="field__label" id={model}>
          Detection model
        </span>
        <SegmentedChoice
          labelledBy={model}
          options={MODEL_CHOICES}
          value={form.model}
          onChange={(chosen) => {
            change("detect", { model: chosen });
          }}
        />
      </div>
      {form.model === "custom" ? (
        <FolderField
          legend="MODEL FILE"
          label="Model file"
          path={form.modelPath}
          needed={form.modelPath === null}
          onChoose={() => {
            void chooseModel();
          }}
        />
      ) : null}
      <div className="field-pair">
        {DETECT_NUMBERS.map((spec) => (
          <NumberField
            key={spec.key}
            spec={spec}
            value={form[spec.key]}
            problem={problem}
            onChange={(value) => {
              change("detect", { [spec.key]: value });
            }}
          />
        ))}
      </div>
    </>
  );
}

function CountFields({ forms, problem }: StepFieldsProps): ReactElement {
  const change = useStepSettings((state) => state.change);
  const rule = useId();
  const form = forms.count;
  const threshold = thresholdSpec(form.rule);
  return (
    <>
      <Checkbox
        label="Include layers"
        checked={form.includeLayers}
        onChange={(includeLayers) => {
          change("count", { includeLayers });
        }}
      />
      <div className="field">
        <span className="field__label" id={rule}>
          Colocalization
        </span>
        <SegmentedChoice
          labelledBy={rule}
          options={RULE_CHOICES}
          value={form.rule}
          onChange={(chosen) => {
            change("count", { rule: chosen });
          }}
        />
      </div>
      {threshold === null ? null : (
        <NumberField
          spec={threshold}
          value={form.threshold}
          problem={problem}
          onChange={(value) => {
            change("count", { threshold: value });
          }}
        />
      )}
    </>
  );
}

/** The one thing the dialog has to tell: a failure, a value that does not fit, or what saving leads to. */
function SettingsBanner({ forms, problem }: StepFieldsProps): ReactElement | null {
  const failure = useStepSettings((state) => state.failure);
  const redo = useStepSettings((state) => state.redo);
  if (failure !== null) {
    return <Banner kind="error" text={failure} />;
  }
  if (problem !== null) {
    return <Banner kind="warning" text={problem.text} />;
  }
  if (redo === null || redo.of !== forms) {
    return null;
  }
  return redo.steps.length === 0 ? <BannerNote>{redoText(redo.steps)}</BannerNote> : <Banner kind="warning" text={redoText(redo.steps)} />;
}

/**
 * The settings of the step that is open, with the banner that tells what
 * saving them leads to; nothing until the project told them.
 */
export function StepSettingsFields(): ReactElement {
  const step = useStepSettings((state) => state.target?.step ?? null);
  const forms = useStepSettings((state) => state.forms);
  const failure = useStepSettings((state) => state.failure);
  if (step === null || forms === null) {
    return <BannerSlot>{failure === null ? null : <Banner kind="error" text={failure} />}</BannerSlot>;
  }
  const problem = settingsProblem(step, forms);
  const Fields = step === "sharpen" ? SharpenFields : step === "detect" ? DetectFields : CountFields;
  return (
    <div className="step-settings">
      <BannerSlot>
        <SettingsBanner forms={forms} problem={problem} />
      </BannerSlot>
      <Fields forms={forms} problem={problem} />
    </div>
  );
}

/** The props of {@link StepSettingsDialog}. */
export interface StepSettingsDialogProps {
  /** Called with the folder of the project once changes are written into it. */
  onSaved(folder: string): void;
}

/**
 * The dialog of the settings of one step of a project: the values in force,
 * what a change makes due before it is saved, and the way back to the
 * defaults. It is open while the store of the step settings has a step
 * whose settings it has read.
 */
export function StepSettingsDialog({ onSaved }: StepSettingsDialogProps): ReactElement {
  const target = useStepSettings((state) => state.target);
  const forms = useStepSettings((state) => state.forms);
  const failed = useStepSettings((state) => state.failure !== null);
  const base = useStepSettings((state) => state.base);
  const previewed = useStepSettings((state) => state.redo !== null && state.redo.of === state.forms);
  const saving = useStepSettings((state) => state.saving);
  const close = useStepSettings((state) => state.close);
  const reset = useStepSettings((state) => state.reset);
  const save = useStepSettings((state) => state.save);
  const changed = target !== null && forms !== null && base !== null && settingsParams(target.step, base, forms) !== null;

  return (
    <Dialog
      // Opened once there is something in it, so that the focus goes to its first setting.
      open={target !== null && (forms !== null || failed)}
      onClose={close}
      title={target === null ? "Settings" : SETTINGS_TITLES[target.step]}
      actions={
        <>
          <span className="step-settings__reset">
            <Button
              variant="quiet"
              disabled={forms === null || saving}
              onPress={() => {
                void reset();
              }}
            >
              Reset to defaults
            </Button>
          </span>
          <Button variant="quiet" onPress={close}>
            Cancel
          </Button>
          <Button
            variant="primary"
            disabled={!changed || !previewed || saving}
            onPress={() => {
              void save().then((saved) => {
                if (saved && target !== null) {
                  close();
                  onSaved(target.folder);
                }
              });
            }}
          >
            Save
          </Button>
        </>
      }
    >
      <StepSettingsFields />
    </Dialog>
  );
}
