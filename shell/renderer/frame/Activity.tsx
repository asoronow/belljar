import { AnimatePresence, motion } from "motion/react";
import type { ReactElement } from "react";

import { Button } from "../components/Button.js";
import { ProgressBar } from "../components/ProgressBar.js";
import { activityOf } from "../jobs-model.mjs";
import { useJobs } from "../stores/context.js";
import { isActive } from "../stores/jobs-store.mjs";
import { useNow } from "./hooks.mjs";
import "./Activity.css";

const FADE = { duration: 0.12 };

/**
 * What the app is doing, on every view: the run under way with its section,
 * stage and time, and the way to stop it. With nothing running it says so.
 */
export function Activity(): ReactElement {
  const jobs = useJobs((state) => state.jobs);
  const cancel = useJobs((state) => state.cancel);
  const active = jobs.filter(isActive);
  const [job] = active;
  const now = useNow(job !== undefined);
  const told = job === undefined ? null : activityOf(job, now);
  const waiting = active.length - 1;

  return (
    <section className="activity" aria-label="Activity" data-tone={job === undefined ? "plain" : "run"}>
      <h2 className="activity__heading">ACTIVITY</h2>
      <AnimatePresence mode="wait" initial={false}>
        {job === undefined || told === null ? (
          <motion.p key="idle" className="activity__idle" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={FADE}>
            Nothing running
          </motion.p>
        ) : (
          <motion.div key={job.id} className="activity__run" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={FADE}>
            <p className="activity__text" role="status">
              {told.text}
            </p>
            <p className="activity__detail">{[told.detail, waiting > 0 ? `${String(waiting)} waiting` : ""].filter((part) => part !== "").join(" · ")}</p>
            <ProgressBar fraction={told.fraction} label={told.text} />
            <Button
              variant="quiet"
              size="small"
              disabled={job.cancelling}
              onPress={() => {
                cancel(job.id);
              }}
            >
              Cancel
            </Button>
          </motion.div>
        )}
      </AnimatePresence>
    </section>
  );
}
