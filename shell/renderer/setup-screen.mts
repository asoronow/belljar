/** A hand-written screen as the frame hosts it: its root element and the heading a reader is moved to. */
export interface Screen {
  readonly element: HTMLElement;
  readonly heading: HTMLElement;
  /** Called each time the screen is put in the window. */
  readonly shown?: () => void;
  /** Called each time the screen is taken out of the window. */
  readonly hidden?: () => void;
}
