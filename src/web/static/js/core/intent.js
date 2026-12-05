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
