import { writable, derived } from 'svelte/store';

export const progressLines = writable([]);
export const currentStage = writable('idle');
export const progressPercent = writable(0);
export const totalElapsed = writable(null);

const stageOrder = [
  'idle',
  'cleanup',
  'cloning',
  'parsing',
  'graph',
  'embedding',
  'persisting',
  'complete'
];

export const stageProgress = derived(
  [currentStage, progressPercent],
  ([$stage, $percent]) => {
    if ($percent > 0) return Math.round($percent);
    const idx = stageOrder.indexOf($stage);
    if (idx === -1) return 0;
    return Math.round((idx / (stageOrder.length - 1)) * 100);
  }
);

export function addProgressLine(stage, message, elapsed = null) {
  const timestamp = new Date().toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit'
  });
  progressLines.update((lines) => [
    ...lines,
    { timestamp, stage, message, elapsed }
  ]);
  if (stage) currentStage.set(stage);
  if (elapsed != null) totalElapsed.set(elapsed);
}

export function clearProgress() {
  progressLines.set([]);
  currentStage.set('idle');
  progressPercent.set(0);
  totalElapsed.set(null);
}

export function setProgressPercent(value) {
  progressPercent.set(value);
}
