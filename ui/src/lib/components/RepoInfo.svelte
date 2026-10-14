<script>
  import { createEventDispatcher } from 'svelte';
  import { repoSummary, currentRepo, provider, model } from '../stores/repoStore.js';

  const dispatch = createEventDispatcher();

  $: summary = $repoSummary || {};
</script>

<aside class="repo-info">
  <div class="top">
    <span class="label">Active repository</span>
    <button type="button" class="reset" on:click={() => dispatch('newrepo')}>New</button>
  </div>

  <h3>{summary.repo_id || $currentRepo || '—'}</h3>
  {#if summary.repo_url}
    <a href={summary.repo_url} target="_blank" rel="noreferrer">{summary.repo_url}</a>
  {/if}

  <dl>
    <div><dt>Files</dt><dd>{summary.files ?? '—'}</dd></div>
    <div><dt>Chunks</dt><dd>{summary.chunks ?? '—'}</dd></div>
    <div><dt>Graph nodes</dt><dd>{summary.graph_nodes ?? '—'}</dd></div>
    <div><dt>Graph edges</dt><dd>{summary.graph_edges ?? '—'}</dd></div>
    <div><dt>Indexed in</dt><dd>{summary.elapsed_s != null ? `${summary.elapsed_s}s` : '—'}</dd></div>
    <div><dt>Device</dt><dd>{summary.device || '—'}</dd></div>
    <div><dt>LLM</dt><dd>{$provider} / {$model}</dd></div>
  </dl>
</aside>

<style>
  .repo-info {
    width: 100%;
    background: var(--surface);
    border-radius: 20px;
    padding: 14px 16px;
    box-shadow: inset 0 0 0 1px var(--hairline);
  }

  .top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
  }

  .label {
    font-size: 11px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-muted);
  }

  .reset {
    border: none;
    background: transparent;
    color: var(--accent);
    font: inherit;
    font-size: 12px;
    cursor: pointer;
  }

  h3 {
    font-size: 16px;
    margin-bottom: 4px;
  }

  a {
    color: var(--fg-secondary);
    font-size: 12px;
    word-break: break-all;
    text-decoration: none;
  }

  a:hover {
    color: var(--accent);
  }

  dl {
    margin-top: 14px;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px 14px;
  }

  div {
    display: flex;
    flex-direction: column;
    gap: 2px;
  }

  dt {
    font-size: 11px;
    color: var(--fg-muted);
  }

  dd {
    font-size: 13px;
    color: var(--fg-primary);
    font-variant-numeric: tabular-nums;
  }
</style>
