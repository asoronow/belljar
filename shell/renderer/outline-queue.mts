import type { InvokeOutcome, Params, ShellApi } from "../api.mjs";

/** The outlines of the labels of sections, asked of the server one request at a time. */
export interface OutlineQueue {
  /**
   * Ask for the outlines of a section no larger than `maxSize` on their
   * longer side. A request for a thumbnail (`small`) waits behind those of
   * the section in the viewer, and is answered null when it was given up.
   */
  ask(folder: string, stem: string, maxSize: number, small: boolean): Promise<InvokeOutcome | null>;
  /** Give up the outlines of thumbnails that are not asked of the server yet. */
  dropSmall(): void;
}

/**
 * Make the queue of the requests for outlines.
 *
 * @remarks The server gives up a request for outlines that waits when
 * another comes in, so they are asked for one at a time.
 */
export function createOutlineQueue(shell: Pick<ShellApi, "invoke">): OutlineQueue {
  const waiting: { readonly params: Params; answer(outcome: InvokeOutcome | null): void; readonly small: boolean }[] = [];
  let answering = false;

  async function answer(): Promise<void> {
    if (answering) {
      return;
    }
    answering = true;
    for (let next = waiting.shift(); next !== undefined; next = waiting.shift()) {
      next.answer(await shell.invoke("view.label_outlines", next.params));
    }
    answering = false;
  }

  return {
    ask(folder, stem, maxSize, small) {
      return new Promise((resolve) => {
        const asking = { params: { project: folder, section: stem, max_size: maxSize }, answer: resolve, small };
        if (small) {
          waiting.push(asking);
        } else {
          waiting.unshift(asking);
        }
        void answer();
      });
    },
    dropSmall() {
      for (const asking of waiting.splice(0)) {
        if (asking.small) {
          asking.answer(null);
        } else {
          waiting.push(asking);
        }
      }
    },
  };
}
