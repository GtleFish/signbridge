import { fillSlots, describeSlots } from "./slots.js";

export function readIntent(turn, vocabulary) {
  if (!turn) return null;
  const slots = fillSlots(turn.signs, vocabulary);
  return {
    ...describeSlots(slots, vocabulary),
    slots,
    labels: turn.signs.map(({ label }) => vocabulary[label]?.text ?? label),
  };
}

export function isCurrentTurn(snapshot, turnId, revision) {
  return snapshot?.turn?.id === turnId && snapshot.turn.committed && snapshot.revision === revision;
}
