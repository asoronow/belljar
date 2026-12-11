import { Dialog as RadixDialog } from "radix-ui";
import { useRef, type ReactElement, type ReactNode } from "react";

import "./Dialog.css";

/** The props of {@link Dialog}. */
export interface DialogProps {
  readonly open: boolean;
  /** Called when the dialog asks to be closed: by Escape, by a press outside it, or by one of its own controls. */
  onClose(): void;
  readonly title: string;
  /** One sentence under the title, read out with it. */
  readonly description?: string;
  readonly children?: ReactNode;
  /** The buttons at its foot, the one that carries on last. */
  readonly actions: ReactNode;
}

/**
 * A question the user answers before anything else: it holds the focus, the
 * view behind it does not scroll, and Escape closes it.
 *
 * @remarks The scroll lock adds a style element to the page. The policy of
 * the window lets it in by the nonce `setStyleNonce` was given.
 */
export function Dialog({ open, onClose, title, description, children, actions }: DialogProps): ReactElement {
  const opener = useRef<Element | null>(null);
  return (
    <RadixDialog.Root
      open={open}
      onOpenChange={(next) => {
        if (!next) {
          onClose();
        }
      }}
    >
      <RadixDialog.Portal>
        <RadixDialog.Overlay className="dialog__shade" />
        <RadixDialog.Content
          className="dialog"
          onOpenAutoFocus={() => {
            opener.current = document.activeElement;
          }}
          // Opened by its `open` alone it has no trigger to hand the focus back to.
          onCloseAutoFocus={(event) => {
            if (opener.current instanceof HTMLElement) {
              event.preventDefault();
              opener.current.focus();
            }
          }}
          {...(description === undefined ? { "aria-describedby": undefined } : {})}
        >
          <RadixDialog.Title className="dialog__title">{title}</RadixDialog.Title>
          {description === undefined ? null : <RadixDialog.Description className="dialog__text">{description}</RadixDialog.Description>}
          {children}
          <div className="dialog__actions">{actions}</div>
        </RadixDialog.Content>
      </RadixDialog.Portal>
    </RadixDialog.Root>
  );
}
