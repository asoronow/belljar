/** The web preferences the one window is created with. */
export interface WindowPreferences {
  readonly preload: string;
  readonly contextIsolation: true;
  readonly nodeIntegration: false;
  readonly sandbox: true;
  readonly devTools: boolean;
}

/**
 * How the page of the window is held: apart from the preload's world, without
 * Node, in the sandbox. The developer tools open only in a development run.
 */
export function windowPreferences(preload: string, isPackaged: boolean): WindowPreferences {
  return {
    preload,
    contextIsolation: true,
    nodeIntegration: false,
    sandbox: true,
    devTools: !isPackaged,
  };
}
