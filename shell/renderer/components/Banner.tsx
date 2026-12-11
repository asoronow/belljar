import { motion } from "motion/react";
import type { ReactElement, ReactNode } from "react";

import type { IconName, Mark, Tone } from "../setup-model.mjs";
import { Icon } from "./Icon.js";
import { SectionProgress, type RunProgress } from "./SectionProgress.js";
import { StatusMark } from "./StatusMark.js";
import "./Banner.css";

/** What a banner tells: something done, something the user is needed for, a failure, or a run under way. */
export type BannerKind = "good" | "warning" | "error" | "running";

const TONES: Readonly<Record<BannerKind, Tone>> = { good: "good", warning: "warn", error: "fail", running: "run" };
const ICONS: Readonly<Record<BannerKind, IconName>> = { good: "check", warning: "alert", error: "cross", running: "busy" };

/** The props of {@link Banner}. */
export interface BannerProps {
  readonly kind: BannerKind;
  /** The one sentence of the banner; a running banner tells its progress instead. */
  readonly text?: string;
  /** Of a running banner, how far the run is. */
  readonly progress?: RunProgress;
  /** Set when the action was taken and waits its turn. */
  readonly waiting?: Mark;
  /** The action that answers the banner, and a way out beside it. */
  readonly children?: ReactNode;
}

/** The one thing a screen has to tell, with the one action that answers it. */
export function Banner({ kind, text, progress, waiting, children }: BannerProps): ReactElement {
  return (
    <motion.div className="banner" data-tone={TONES[kind]} initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.12 }}>
      <Icon name={ICONS[kind]} size={18} />
      {progress === undefined ? (
        <>
          <span className="banner__text">{text}</span>
          {waiting === undefined ? null : <StatusMark mark={waiting} variant="bare" />}
          {children}
        </>
      ) : (
        <SectionProgress {...progress}>{children}</SectionProgress>
      )}
    </motion.div>
  );
}

/** The props of {@link BannerSlot}. */
export interface BannerSlotProps {
  /** The id a control names the slot by, when what is in it describes the control. */
  readonly id?: string;
  /** The banner, a plain note, or nothing. */
  readonly children?: ReactNode;
}

/**
 * Where the one banner of a screen goes.
 *
 * @remarks The slot stays in the page and only what is in it changes: a live
 * region is read out when its content changes, not when it is itself put in.
 */
export function BannerSlot({ id, children }: BannerSlotProps): ReactElement {
  return (
    <div className="banner-slot" id={id} role="status" aria-live="polite">
      {children}
    </div>
  );
}

/** A plain line in the banner slot: something to know that asks for nothing. */
export function BannerNote({ children }: { readonly children: ReactNode }): ReactElement {
  return <p className="banner-slot__note">{children}</p>;
}
