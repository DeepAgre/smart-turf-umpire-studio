/* Human review of a completed tracking run; model weights never change here. */
(() => {
  "use strict";
  const el = id => document.getElementById(id);
  const panel = el("tracking-feedback");
  let job = null;
  let pending = false;
  let sequence = 0;

  function show(record) {
    el("tracking-feedback-note").value = record.note || "";
    for (const [id, rating] of [["tracking-good", "good"], ["tracking-bad", "needs_correction"]]) {
      el(id).setAttribute("aria-pressed", String(record.rating === rating));
    }
    el("tracking-feedback-message").textContent = record.rating === "good"
      ? "Saved this clip, model, and detection trace as a good review. The model is unchanged."
      : record.rating === "needs_correction"
        ? "Saved this failed run for review. Label the missed ball or false target at the current frame to teach a later model."
        : "Check the full clip before choosing a rating.";
  }

  async function save(rating) {
    if (!job || pending) return;
    pending = true;
    el("tracking-good").disabled = el("tracking-bad").disabled = true;
    const id = job.id;
    try {
      const response = await fetch(`/api/umpire/tracking/${id}/feedback`, {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({rating, note: el("tracking-feedback-note").value}),
      });
      const record = await response.json();
      if (!response.ok) throw Error(typeof record.detail === "string" ? record.detail : "Could not save tracking review.");
      if (job?.id === id) show(record);
    } catch (error) {
      if (job?.id === id) el("tracking-feedback-message").textContent = error.message;
    } finally {
      pending = false;
      el("tracking-good").disabled = el("tracking-bad").disabled = false;
    }
  }

  el("tracking-good").onclick = () => save("good");
  el("tracking-bad").onclick = () => save("needs_correction");
  el("tracking-label-frames").onclick = () => {
    if (!job) return;
    const seconds = job.start_s + el("tracking-video").currentTime;
    el("tracking-label-frames").href = "/app/annotate.html?" + new URLSearchParams({
      video_id: job.video_id, start: String(job.start_s), end: String(job.end_s),
      time: seconds.toFixed(3),
    });
  };
  window.addEventListener("ball-tracking-result", async ({detail}) => {
    const next = detail.job?.status === "finished" ? detail.job : null;
    if (next?.id === job?.id) return;
    job = next;
    panel.hidden = !job;
    const token = ++sequence;
    if (!job) return;
    el("tracking-label-frames").href = "/app/annotate.html?" + new URLSearchParams({
      video_id: job.video_id, start: String(job.start_s), end: String(job.end_s),
    });
    show({});
    try {
      const response = await fetch(`/api/umpire/tracking/${job.id}/feedback`);
      const record = await response.json();
      if (!response.ok) throw Error("Could not load tracking review.");
      if (token === sequence) show(record);
    } catch (error) {
      if (token === sequence) el("tracking-feedback-message").textContent = error.message;
    }
  });
})();
