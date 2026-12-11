// Loaded into the running window by the check that drives it: the components no screen
// shows yet, drawn over the page so that the policy of the window applies to them.
import { useState, type ReactElement } from "react";
import { createRoot } from "react-dom/client";

import { Button } from "../components/Button.js";
import { Dialog } from "../components/Dialog.js";
import { Tabs } from "../components/Tabs.js";
import { Tooltip } from "../components/Tooltip.js";
import { setStyleNonce } from "../style-nonce.mjs";

function Check(): ReactElement {
  const [open, setOpen] = useState(false);
  const [tab, setTab] = useState<"one" | "two">("one");
  return (
    <div id="window-check">
      <Tooltip text="Opens the dialog">
        <button type="button" className="button button--quiet" id="check-open" onClick={() => { setOpen(true); }}>
          Open dialog
        </button>
      </Tooltip>
      <Tabs<"one" | "two">
        label="Check"
        value={tab}
        onChange={setTab}
        tabs={[
          { id: "one", label: "One", content: <p id="check-one">First</p> },
          { id: "two", label: "Two", content: <p id="check-two">Second</p> },
        ]}
      />
      <Dialog
        open={open}
        onClose={() => { setOpen(false); }}
        title="Remove the project?"
        description="Its files stay where they are."
        actions={
          <>
            <Button variant="quiet" onPress={() => { setOpen(false); }}>Keep</Button>
            <Button variant="primary" onPress={() => { setOpen(false); }}>Remove</Button>
          </>
        }
      />
    </div>
  );
}

setStyleNonce(document);
const sheet = document.createElement("link");
sheet.rel = "stylesheet";
sheet.href = new URL("./window-check.css", import.meta.url).href;
document.head.append(sheet);
const host = document.createElement("div");
document.querySelector(".main")?.prepend(host);
createRoot(host).render(<Check />);
