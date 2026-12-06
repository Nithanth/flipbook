/** One definition per metric term, shared by every table header and card that shows it. */
export const GLOSSARY = {
  pass1: "Accuracy on the frozen eval manifest: the fraction of questions answered correctly.",
  passK: "Fraction of questions where at least one of the k samples was correct - the headroom above pass@1.",
  k: "Samples drawn per question. pass@k and per-question pass rates are computed over these k samples.",
  effort: "Reasoning-effort setting the model was prompted with (0-1). Higher = asked to think longer.",
  flips: "Questions that changed correctness vs baseline, shown as regressions R (right→wrong) / gains G (wrong→right). Noise flips are roughly symmetric; flips leaning one way are a stronger sign than an even split.",
  divNats: "Mean per-token log-prob shift of the checkpoint vs base, scored on the baseline's own traces. Positive = the checkpoint assigns the baseline's traces higher probability than the baseline did (sharpened onto its own distribution); negative = it moved away from them. ~0 = unchanged policy.",
  sumNats: "Total log-prob shift of the checkpoint vs base, summed over every token of the baseline's own trace. Positive = the checkpoint assigns these traces higher probability; negative = it moved away from them.",
  firstDiv: "Token position where the two models' per-token log-probs first diverge materially - roughly where the checkpoint starts reasoning differently.",
  pSkip: "Probability of ending the response at token 0 (emit nothing). A jump means the checkpoint wants to skip the question entirely.",
  effortGap: "Log-prob difference between effort=0.9 and effort=0.2 prompts on the same trace, in nats. Large = effort conditioning still modulates the model; ~0 = the dial is dead.",
} as const;
