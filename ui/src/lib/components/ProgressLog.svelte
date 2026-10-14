<script>
  import { progressLines, stageProgress, totalElapsed } from '../stores/progressStore.js';
  import { afterUpdate } from 'svelte';

  let logContainer;

  afterUpdate(() => {
    if (logContainer) {
      logContainer.scrollTop = logContainer.scrollHeight;
    }
  });
</script>

<section class="progress-panel">
  <header>
    <div>
      <h2>Indexing</h2>
      <p>Live build log</p>
    </div>
    <div class="meta">
      <span>{$stageProgress}%</span>
      {#if $totalElapsed != null}
        <span>{Number($totalElapsed).toFixed(1)}s</span>
      {/if}
    </div>
  </header>

  <div class="bar">
    <div class="fill" style="width: {$stageProgress}%"></div>
  </div>

  <div class="log" bind:this={logContainer} role="log" aria-live="polite">
    {#each $progressLines as line}
      <div class="line">
        <span class="time">{line.timestamp}</span>
        <span class="stage">{line.stage}</span>
        <span class="msg">{line.message}</span>
      </div>
    {:else}
      <div class="line muted">Waiting for server…</div>
    {/each}
  </div>
</section>

<style>
  .progress-panel {
    height: 100%;
    display: flex;
    flex-direction: column;
    gap: 12px;
    padding: 20px;
    min-height: 0;
  }

  header {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 12px;
  }

  h2 {
    font-size: 13px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-muted);
  }

  p {
    font-size: 12px;
    color: var(--fg-faint);
  }

  .meta {
    display: flex;
    gap: 10px;
    font-variant-numeric: tabular-nums;
    font-size: 12px;
    color: var(--fg-secondary);
  }

  .bar {
    height: 3px;
    background: var(--surface);
    border-radius: 999px;
    overflow: hidden;
  }

  .fill {
    height: 100%;
    background: var(--accent);
    transition: width 0.25s ease;
  }

  .log {
    flex: 1;
    min-height: 0;
    overflow: auto;
    font-family: 'IBM Plex Mono', ui-monospace, monospace;
    font-size: 12px;
    line-height: 1.7;
    color: var(--fg-secondary);
  }

  .line {
    display: grid;
    grid-template-columns: 72px 88px 1fr;
    gap: 10px;
    padding: 2px 0;
  }

  .time {
    color: var(--fg-faint);
  }

  .stage {
    color: var(--accent);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }

  .msg {
    color: var(--fg-secondary);
    word-break: break-word;
  }

  .muted {
    color: var(--fg-faint);
    display: block;
  }
</style>
