<script>
  import { activeFile, fileContent, highlightLine, codeLoading } from '../stores/codeStore.js';
  import { afterUpdate } from 'svelte';

  let scroller;

  $: lines = ($fileContent || '').replace(/\r\n/g, '\n').split('\n');

  afterUpdate(() => {
    if ($highlightLine && scroller) {
      const el = scroller.querySelector(`[data-line='${$highlightLine}']`);
      el?.scrollIntoView({ block: 'center', behavior: 'smooth' });
    }
  });
</script>

<section class="code-viewer">
  <header>
    <h2>{$activeFile || 'Code'}</h2>
    {#if $highlightLine}
      <span>L{$highlightLine}</span>
    {/if}
  </header>

  <div class="body" bind:this={scroller}>
    {#if $codeLoading}
      <p class="empty">Loading…</p>
    {:else if !$activeFile}
      <p class="empty">Select a file or click a source link</p>
    {:else}
      <div class="code">
        {#each lines as line, i}
          <div class="line" class:hi={$highlightLine === i + 1} data-line={i + 1}>
            <span class="n">{i + 1}</span>
            <span class="t">{line.length ? line : ' '}</span>
          </div>
        {/each}
      </div>
    {/if}
  </div>
</section>

<style>
  .code-viewer {
    height: 100%;
    display: flex;
    flex-direction: column;
    min-height: 0;
    background: rgba(18, 20, 15, 0.95);
    border-radius: 18px;
    box-shadow: inset 0 0 0 1px var(--hairline);
    overflow: hidden;
  }

  header {
    display: flex;
    justify-content: space-between;
    gap: 12px;
    padding: 12px 14px;
    border-bottom: 1px solid var(--hairline);
  }

  h2 {
    font-size: 12px;
    color: var(--fg-secondary);
    font-family: 'IBM Plex Mono', ui-monospace, monospace;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  header span {
    font-size: 11px;
    color: var(--accent);
  }

  .body {
    flex: 1;
    overflow: auto;
    min-height: 0;
  }

  .code {
    padding: 8px 0 16px;
    font-family: 'IBM Plex Mono', ui-monospace, monospace;
    font-size: 12px;
    line-height: 1.5;
    color: var(--fg-secondary);
  }

  .line {
    display: grid;
    grid-template-columns: 48px minmax(0, 1fr);
  }

  .line.hi {
    background: rgba(126, 168, 92, 0.18);
  }

  .n {
    text-align: right;
    padding: 0 10px;
    color: var(--fg-faint);
    user-select: none;
  }

  .t {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    word-break: break-word;
  }

  .empty {
    padding: 16px;
    color: var(--fg-faint);
    font-size: 12px;
  }
</style>
