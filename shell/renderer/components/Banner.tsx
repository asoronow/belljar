import { motion } from "motion/react";
import { Popover } from "radix-ui";
import { useLayoutEffect, useRef, useState, type ReactElement, type ReactNode, type RefObject } from "react";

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
  /** What there is to tell beyond the one line, opened from the banner and never shown in it. */
  readonly details?: ReactNode;
  /** The action that answers the banner, and a way out beside it. */
  readonly children?: ReactNode;
}

/** Whether a line of text is cut short by the box it is in, at the width the box has. */
function useCut(line: RefObject<HTMLElement | null>, text: string): boolean {
  const [cut, setCut] = useState(false);
  useLayoutEffect(() => {
    const element = line.current;
    if (element === null) {
      return undefined;
    }
    const measure = (): void => {
      setCut(element.scrollWidth > element.clientWidth);
    };
    measure();
    const watch = new ResizeObserver(measure);
    watch.observe(element);
    return () => {
      watch.disconnect();
    };
  }, [line, text]);
  return cut;
}

/**
 * The one thing a screen has to tell, with the one action that answers it,
 * in a strip of one line.
 *
 * @remarks The strip never grows. A sentence too long for it is cut short
 * with its whole text behind Details, as is what `details` holds; the whole
 * sentence stays in the page for a reader.
 */
export function Banner({ kind, text, progress, waiting, details, children }: BannerProps): ReactElement {
  const line = useRef<HTMLSpanElement>(null);
  const told = progress === undefined ? (text ?? "") : [progress.text, progress.detail ?? ""].filter((part) => part !== "").join(" · ");
  const cut = useCut(line, told);
  const more =
    details == null && !cut ? null : (
      <Popover.Root>
        <Popover.Trigger className="button button--quiet">
          <span>Details</span>
        </Popover.Trigger>
        <Popover.Portal>
          <Popover.Content className="banner-details" align="end" sideOffset={6} collisionPadding={16}>
            {details ?? <p>{told}</p>}
          </Popover.Content>
        </Popover.Portal>
      </Popover.Root>
    );
  return (
    <motion.div className="banner" data-tone={TONES[kind]} initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.12 }}>
      <Icon name={ICONS[kind]} size={16} />
      {progress === undefined ? (
        <>
          <span className="banner__text" title={text} ref={line}>
            {text}
          </span>
          {waiting === undefined ? null : <StatusMark mark={waiting} variant="bare" />}
          {more}
          {children}
        </>
      ) : (
        <SectionProgress {...progress} textRef={line}>
          {more}
          {children}
        </SectionProgress>
      )}
    </motion.div>
  );
}

/** The props of {@link BannerSlot}. */
export interface BannerSlotProps {
  /** The id a control names the slot by, when what is in it describes the control. */
  readonly id?: string;
  /**
   * Set where the banner stands in place of content that could not be shown:
   * the slot then takes no room while it is empty.
   */
  readonly collapses?: boolean;
  /** The banner, a plain note, or nothing. */
  readonly children?: ReactNode;
}

/**
 * Where the one banner of a screen goes, directly under its heading row.
 *
 * @remarks The slot is always in the page at the height of one banner, so
 * that a banner coming, changing or going moves nothing else; an empty slot
 * shows nothing. It is a live region, read out when its content changes and
 * not when it is itself put in.
 */
export function BannerSlot({ id, collapses = false, children }: BannerSlotProps): ReactElement {
  return (
    <div className="banner-slot" id={id} role="status" aria-live="polite" data-collapses={collapses ? "" : undefined}>
      {children}
    </div>
  );
}

/** A plain line in the banner slot: something to know that asks for nothing. */
export function BannerNote({ children }: { readonly children: ReactNode }): ReactElement {
  return <p className="banner-slot__note">{children}</p>;
}
