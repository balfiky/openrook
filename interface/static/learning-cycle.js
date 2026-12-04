// Shared by the owner-only Study and Changes pages.
export function learningCycle(cycle, el) {
  const box = el("div", "life-list");
  const label = (value) => String(value || "").replaceAll("_", " ");
  const decimal = (value) => typeof value === "number" ? value.toFixed(3) : "—";
  if (cycle.read) box.append(el("div", "muted", "Material read"), el("blockquote", "changes-evidence", cycle.read));
  if (cycle.reason) box.append(el("p", "muted", label(cycle.reason)));
  for (const step of cycle.steps || []) {
    const row = el("div", "changes-step");
    const subject = [step.domain, step.key].filter(Boolean).join(" · ") || "Proposal";
    row.append(el("strong", "", subject + " · " + label(step.status)));
    if (step.reason || step.proposal_reason) {
      row.append(el("p", "muted", [label(step.reason), step.proposal_reason].filter(Boolean).join(" · ")));
    }
    if (step.evidence) row.append(el("blockquote", "changes-evidence", step.evidence));
    if (step.reach) {
      const reach = step.reach;
      const dimensions = [["Resonance", reach.resonance], ["Open-mindedness", reach.openness],
        ["Gate", reach.gate_sum], ["Cap", reach.cap], ["Away from birth", reach.displacement],
        ["Elasticity", reach.elasticity], ["Ordinary pull", reach.ordinary_pull]];
      row.append(el("p", "muted", dimensions.filter(([, value]) => typeof value === "number")
        .map(([name, value]) => name + " " + decimal(value)).join(" · ")));
      for (const term of reach.terms || []) {
        const used = typeof term.habituation === "number" && term.habituation > 0
          ? " · used to it " + decimal(term.habituation) + ", felt " + decimal(term.felt) : "";
        row.append(el("div", "", (term.key || term.person || term.record) + " · " + decimal(term.term) + used));
      }
      for (const tie of reach.ties || []) {
        const target = [tie.person || tie.record, ...(tie.episodes || [])].filter(Boolean).join(" · ");
        row.append(el("div", "muted", [target, tie.stood ? "Verified tie" : label(tie.why)].filter(Boolean).join(" · ")));
        if (tie.evidence) row.append(el("blockquote", "changes-evidence", tie.evidence));
      }
    }
    box.append(row);
  }
  const detail = el("details");
  detail.append(el("summary", "", "Before and after, and history shown"),
    el("pre", "output study-raw", JSON.stringify({
      mood: cycle.mood, changes: cycle.changes, history: cycle.history,
    }, null, 2)));
  box.append(detail);
  return box;
}
