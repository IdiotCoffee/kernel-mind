import { writable, derived } from 'svelte/store';

export const repoUrl = writable('');
export const provider = writable(null);
export const apiKey = writable('');
export const model = writable('');
export const reasoningEffort = writable('low');
export const isIndexing = writable(false);
export const repoIndexed = writable(false);
export const currentRepo = writable(null);
export const repoSummary = writable(null);
export const phase = writable('setup'); // setup | indexing | ready

export const needsApiKey = derived(provider, ($provider) =>
  $provider === 'openai' || $provider === 'sarvam'
);

export const canStartIndexing = derived(
  [repoUrl, provider, model, apiKey, needsApiKey, isIndexing],
  ([$repoUrl, $provider, $model, $apiKey, $needsApiKey, $isIndexing]) => {
    if ($isIndexing) return false;
    if (!$provider || !$model) return false;
    if ($needsApiKey && !$apiKey.trim()) return false;
    // Empty URL is allowed (uses default template repo)
    return true;
  }
);

export function resetRepoStore() {
  repoUrl.set('');
  provider.set(null);
  apiKey.set('');
  model.set('');
  reasoningEffort.set('low');
  isIndexing.set(false);
  repoIndexed.set(false);
  currentRepo.set(null);
  repoSummary.set(null);
  phase.set('setup');
}
