import { createContext, useContext, type ReactElement, type ReactNode } from "react";
import { useStore } from "zustand";

import type { ShellApi } from "../../api.mjs";
import type { OutlineQueue } from "../outline-queue.mjs";
import type { LabelEditsState, LabelEditsStore } from "../stores/label-edits-store.mjs";
import type { ReviewState, ReviewStore } from "../stores/review-store.mjs";

/** What the review of an alignment is drawn from, made for one visit of the screen. */
export interface ReviewStores {
  /** What the thumbnails ask of the main process. */
  readonly shell: Pick<ShellApi, "invoke">;
  readonly review: ReviewStore;
  readonly edits: LabelEditsStore;
  /** The queue the outlines of the viewer and of the thumbnails are asked through. */
  readonly outlines: OutlineQueue;
}

const ReviewContext = createContext<ReviewStores | null>(null);

/** The props of {@link ReviewProvider}. */
export interface ReviewProviderProps {
  readonly stores: ReviewStores;
  readonly children: ReactNode;
}

/** Hand the stores of a review to every component under it. */
export function ReviewProvider({ stores, children }: ReviewProviderProps): ReactElement {
  return <ReviewContext.Provider value={stores}>{children}</ReviewContext.Provider>;
}

/**
 * The stores of the review a component is drawn under.
 *
 * @throws When the component is not under a {@link ReviewProvider}.
 */
export function useReviewStores(): ReviewStores {
  const stores = useContext(ReviewContext);
  if (stores === null) {
    throw new Error("The review is read under a ReviewProvider");
  }
  return stores;
}

/** Read from the review; the component is drawn again when what the selector picks changes. */
export function useReview<Picked>(selector: (state: ReviewState) => Picked): Picked {
  return useStore(useReviewStores().review, selector);
}

/** Read from the edits of the labels; the component is drawn again when what the selector picks changes. */
export function useLabelEdits<Picked>(selector: (state: LabelEditsState) => Picked): Picked {
  return useStore(useReviewStores().edits, selector);
}
