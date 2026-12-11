import { Fragment, useEffect, useId, useRef, type ReactElement, type ReactNode } from "react";

import type { FolderPurpose } from "../../api.mjs";
import { BackLink } from "../components/BackLink.js";
import { Banner, BannerNote, BannerSlot } from "../components/Banner.js";
import { Button } from "../components/Button.js";
import { Checkbox } from "../components/Checkbox.js";
import { Field } from "../components/Field.js";
import { FolderField } from "../components/FolderField.js";
import { Icon } from "../components/Icon.js";
import { SegmentedChoice } from "../components/SegmentedChoice.js";
import { ScreenHeading, focusIfLost } from "../frame/Screen.js";
import {
  AGE_CHOICES,
  HEMISPHERE_CHOICES,
  IMAGE_HINTS,
  IMAGE_TYPE_CHOICES,
  LEGACY_FOLDERS,
  NAME_LIMIT,
  editParams,
  needOf,
  needText,
  notImportedText,
  redoText,
  renameOf,
  shownName,
} from "../new-project-model.mjs";
import { regionTag } from "../positions-model.mjs";
import { projectHash, sectionsText } from "../projects-model.mjs";
import { IMAGE_MARKS, IMAGE_SIZE_HINT, largeText, refusedText, type SectionEntry } from "../section-model.mjs";
import { useApp, useJobs, useProjectForm } from "../stores/context.js";
import { isBusy, type FormFolder, type ProjectFormState } from "../stores/project-form-store.mjs";
import { SectionImage } from "./ImageList.js";
import "./ImageList.css";
import "./ProjectFormScreen.css";

const PIXEL_UNIT = "µm / px";

/** The props of {@link PairingList}. */
interface PairingListProps {
  readonly sections: readonly SectionEntry[];
  /** Whether the detection image of each section is shown beside its alignment image. */
  readonly detection: boolean;
}

/** The sections a project would be made of, one row each, with the images the server paired for it. */
function PairingList({ sections, detection }: PairingListProps): ReactElement {
  return (
    <ol className="image-list" aria-label="Images of the sections">
      {sections.map((section) => {
        const tag = regionTag(section.region);
        return (
          <li key={section.stem}>
            <div className="image-list__row">
              <span className="image-list__stem">
                {section.stem}
                {tag === null ? null : <span className="region-tag">{tag}</span>}
              </span>
              <SectionImage mark={IMAGE_MARKS.alignment} told={section.alignment} />
              {detection ? <SectionImage mark={IMAGE_MARKS.detection} told={section.detection} /> : null}
            </div>
          </li>
        );
      })}
    </ol>
  );
}

/** The one thing a project form has to tell, with the key that tells one telling from another. */
interface Told {
  readonly key: string;
  readonly banner: ReactNode;
}

/** The pairing, when it is of the folders the form names; null while there is none of them. */
function shownPairing({ form, pairing }: Pick<ProjectFormState, "form" | "pairing">): ProjectFormState["pairing"] {
  return pairing !== null && pairing.images === form.images && pairing.detectionImages === form.detectionImages && pairing.multichannel === form.multichannel
    ? pairing
    : null;
}

/** The props of {@link ProjectFormScreen}. */
export interface ProjectFormScreenProps {
  /** The folder of the project to edit; left out, the form makes a new project. */
  readonly folder?: string;
}

/**
 * The New project and Edit project screens: the folders of the images, how
 * the server would pair them into sections, and the settings of the animal
 * and the imaging. A new project can be imported from the folders of an
 * older version instead; an edit tells which steps it has run again before
 * it is saved.
 */
export function ProjectFormScreen({ folder }: ProjectFormScreenProps): ReactElement {
  const editing = folder !== undefined;
  const state = useProjectForm(editing, (held) => held);
  const lacking = useApp((app) => app.setupNeeded === true);
  const cancel = useJobs((jobs) => jobs.cancel);
  const creatingId = state.creating?.id ?? null;
  const cancelling = useJobs((jobs) => creatingId !== null && jobs.jobs.some((job) => job.id === creatingId && job.cancelling));
  const heading = useRef<HTMLHeadingElement>(null);
  const id = useId();
  const { form, original, redo, legacy, imported, creating, failure, refusal, change, chooseFolder, chooseLegacyFolder, load } = state;

  useEffect(() => {
    if (folder !== undefined) {
      void load(folder);
    }
  }, [folder, load]);

  const need = needOf(form);
  const busy = isBusy(state);
  const shown = shownPairing(state);
  const changed =
    original !== null && (renameOf(original, form) !== null || JSON.stringify(editParams(original, form)) !== JSON.stringify(editParams(original, original)));
  // An edit is saved only once what it leads to is shown.
  const led = redo !== null && redo.of === form ? redo.steps : null;
  const unread = shown === null ? null : refusedText(shown.sections);
  const large = shown === null ? null : largeText(shown.sections);
  const locked = need !== null || shown === null || unread !== null || busy || lacking || (editing && (!changed || led === null));
  const importing = legacy !== null;

  function told(): Told {
    if (creating !== null) {
      return {
        key: "creating",
        banner: (
          <Banner kind="running" progress={cancelling ? { text: "Cancelling", fraction: null } : { text: creating.text, fraction: creating.fraction }}>
            <Button
              variant="quiet"
              disabled={cancelling}
              onPress={() => {
                cancel(creating.id);
              }}
            >
              Cancel
            </Button>
          </Banner>
        ),
      };
    }
    if (imported !== null) {
      const { left } = imported;
      return {
        key: `imported:${imported.folder}`,
        banner: (
          <Banner
            kind="warning"
            text={notImportedText(left.lines.length + left.more)}
            details={
              <ul className="note-list">
                {left.lines.map((line) => (
                  <li key={line}>{line}</li>
                ))}
                {left.more > 0 ? <li>{`and ${String(left.more)} more, in logs/import-report.json`}</li> : null}
              </ul>
            }
          >
            <Button variant="primary" onPress={state.openImported}>
              Open project
            </Button>
          </Banner>
        ),
      };
    }
    if (lacking) {
      return {
        key: "setup",
        banner: (
          <Banner kind="warning" text="Setup is needed">
            <Button variant="primary" href="#setup">
              Open Setup
            </Button>
          </Banner>
        ),
      };
    }
    const problem = failure ?? refusal ?? unread;
    if (problem !== null) {
      return { key: `problem:${problem}`, banner: <Banner kind="error" text={problem} /> };
    }
    if (need !== null) {
      return { key: `need:${need}`, banner: <Banner kind="warning" text={needText(need)} /> };
    }
    if (changed && led !== null) {
      const text = [redoText(led), ...(large === null ? [] : [large])].join(" · ");
      return { key: `redo:${text}`, banner: led.length === 0 && large === null ? <BannerNote>{text}</BannerNote> : <Banner kind="warning" text={text} /> };
    }
    if (large !== null) {
      return { key: `large:${large}`, banner: <Banner kind="warning" text={large} /> };
    }
    return { key: "none", banner: null };
  }
  const telling = told();

  const mounted = useRef(false);
  useEffect(() => {
    // A pressed button leaves with its banner, and the focus with it.
    if (mounted.current) {
      focusIfLost(heading);
    }
    mounted.current = true;
  }, [telling.key]);

  function folderProps(key: FormFolder, purpose: FolderPurpose, fixed: boolean): { readonly path: string | null; readonly onChoose?: () => void } {
    return { path: form[key], ...(fixed ? {} : { onChoose: () => void chooseFolder(purpose, key) }) };
  }
  const sizeHint = IMAGE_SIZE_HINT === null ? null : <p className="field-panel__hint">{IMAGE_SIZE_HINT}</p>;
  const submitLabel = editing ? "Save changes" : importing ? "Import project" : "Create project";
  const submit = (
    <button
      type="button"
      className={`button button--${locked ? "locked" : "primary"}`}
      aria-disabled={locked}
      aria-describedby={`${id}-banner`}
      onClick={() => {
        if (!locked) {
          void state.submit();
        }
      }}
    >
      {locked ? <Icon name="lock" /> : null}
      <span>{submitLabel}</span>
      {locked ? <span className="visually-hidden"> (locked)</span> : null}
    </button>
  );

  return (
    <div className="screen screen--form">
      <div className="screen__top">
        {editing ? <BackLink href={projectHash(folder)}>Project</BackLink> : null}
        <ScreenHeading headingRef={heading}>{editing ? "Edit project" : importing ? "Import project" : "New project"}</ScreenHeading>
        {editing ? null : (
          <Button variant="quiet" href="#projects">
            Back
          </Button>
        )}
        {submit}
      </div>
      <BannerSlot id={`${id}-banner`}>
        <Fragment key={telling.key}>{telling.banner}</Fragment>
      </BannerSlot>
      <form
        className="form"
        inert={busy}
        onSubmit={(event) => {
          event.preventDefault();
        }}
      >
        <fieldset className="field-panel form__name">
          <legend className="field-panel__legend">01 NAME</legend>
          <Field
            label="Project name"
            value={shownName(form)}
            maxLength={NAME_LIMIT}
            placeholder="The name of the project folder"
            invalid={need === "name"}
            onChange={(name) => {
              change({ name });
            }}
          />
        </fieldset>
        <FolderField
          legend="02 ALIGNMENT IMAGES"
          label="Alignment images folder"
          empty="No folder chosen"
          needed={!busy && need === "images"}
          hint={IMAGE_HINTS.alignment}
          {...folderProps("images", "images", editing)}
        >
          {sizeHint}
        </FolderField>
        <FolderField
          legend="03 DETECTION IMAGES"
          label="Detection images folder"
          empty="Not used"
          hint={IMAGE_HINTS.detection}
          onRemove={() => {
            change({ detectionImages: null });
          }}
          {...folderProps("detectionImages", "images", false)}
        >
          {form.detectionImages === null ? null : (
            <Checkbox
              label="Multichannel"
              checked={form.multichannel}
              onChange={(multichannel) => {
                change({ multichannel });
              }}
            />
          )}
          {sizeHint}
        </FolderField>
        {shown === null ? null : (
          <fieldset className="field-panel">
            <legend className="field-panel__legend">04 SECTIONS</legend>
            <p className="panel__note">{sectionsText(shown.sections.length)}</p>
            <PairingList sections={shown.sections} detection={shown.detectionImages !== null} />
          </fieldset>
        )}
        <fieldset className="field-panel">
          <legend className="field-panel__legend">05 ANIMAL AND IMAGING</legend>
          <div className="field">
            <span className="field__label" id={`${id}-age`}>
              Age
            </span>
            <SegmentedChoice
              mono
              labelledBy={`${id}-age`}
              options={AGE_CHOICES}
              value={form.age}
              onChange={(age) => {
                change({ age });
              }}
            />
          </div>
          <div className="field-pair">
            <Field
              label="Pixel size"
              kind="number"
              value={form.pixelSize}
              unit={PIXEL_UNIT}
              unitHint=", a number above 0, or empty when it is not known"
              placeholder="not set"
              invalid={need === "pixelSize"}
              onChange={(pixelSize) => {
                change({ pixelSize });
              }}
            />
            {form.detectionImages === null ? null : (
              <Field
                label="Detection pixel size"
                kind="number"
                value={form.detectionPixelSize}
                unit={PIXEL_UNIT}
                unitHint=", a number above 0, or empty to work it out from the sizes of the two images"
                placeholder="derived"
                invalid={need === "detectionPixelSize"}
                onChange={(detectionPixelSize) => {
                  change({ detectionPixelSize });
                }}
              />
            )}
          </div>
          <div className="field">
            <span className="field__label" id={`${id}-hemispheres`}>
              Each image shows
            </span>
            <SegmentedChoice
              labelledBy={`${id}-hemispheres`}
              options={HEMISPHERE_CHOICES}
              value={form.hemispheres}
              onChange={(hemispheres) => {
                change({ hemispheres });
              }}
            />
          </div>
          <div className="field">
            <span className="field__label" id={`${id}-image-type`}>
              Image type
            </span>
            <SegmentedChoice
              labelledBy={`${id}-image-type`}
              options={IMAGE_TYPE_CHOICES}
              value={form.imageType}
              onChange={(imageType) => {
                change({ imageType });
              }}
            />
          </div>
        </fieldset>
        <FolderField
          legend={editing ? "06 SAVED IN" : "06 SAVE TO"}
          label="Project folder"
          empty="No folder chosen"
          needed={!busy && need === "folder"}
          {...folderProps("folder", "project", editing)}
        />
        {legacy === null ? null : (
          <fieldset className="field-panel">
            <legend className="field-panel__legend">07 OLDER VERSION FOLDERS</legend>
            {LEGACY_FOLDERS.map(({ source, label }) => {
              const chosen = legacy[source] ?? null;
              return (
                <div className="field" key={source}>
                  <span className="field__label">{label}</span>
                  <div className="field-panel__row">
                    <span className="path" role="group" aria-label={`${label} folder`} {...(chosen === null ? { "data-empty": "" } : {})}>
                      {chosen ?? "Not used"}
                    </span>
                    <Button variant="quiet" label={`Choose the ${label.toLowerCase()} folder`} onPress={() => void chooseLegacyFolder(source)}>
                      Choose
                    </Button>
                  </div>
                </div>
              );
            })}
          </fieldset>
        )}
        {editing ? null : (
          <div>
            <Button variant="quiet" onPress={state.toggleImport}>
              {importing ? "New project instead" : "Import from an older version"}
            </Button>
          </div>
        )}
      </form>
    </div>
  );
}
