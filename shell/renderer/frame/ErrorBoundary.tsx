import { Component, type ReactNode } from "react";

import { Banner, BannerSlot } from "../components/Banner.js";
import { Button } from "../components/Button.js";

/** The props of {@link ErrorBoundary}. */
export interface ErrorBoundaryProps {
  readonly children: ReactNode;
}

/** Whether the view under an {@link ErrorBoundary} failed to draw. */
interface ErrorBoundaryState {
  readonly failed: boolean;
}

/**
 * Keeps a view that failed to draw from taking the frame with it: the rail
 * stays, and the view is replaced by one banner that offers to load the
 * window again.
 *
 * @remarks Given a new `key` it starts over, so going to another view leaves
 * the failure behind.
 */
export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  override state: ErrorBoundaryState = { failed: false };

  /** Mark the view as failed when something under it throws while drawing. */
  static getDerivedStateFromError(): ErrorBoundaryState {
    return { failed: true };
  }

  override componentDidCatch(error: unknown): void {
    console.error(error);
  }

  /** Draw the children, or the banner in their place once one of them has failed. */
  override render(): ReactNode {
    if (!this.state.failed) {
      return this.props.children;
    }
    return (
      <div className="screen">
        <h1 className="screen__heading">Something went wrong</h1>
        <BannerSlot>
          <Banner kind="error" text="This view could not be shown">
            <Button
              variant="primary"
              onPress={() => {
                window.location.reload();
              }}
            >
              Reload
            </Button>
          </Banner>
        </BannerSlot>
      </div>
    );
  }
}
