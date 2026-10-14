<script>
  import { createEventDispatcher } from 'svelte';
  import { fileTree, activeFile } from '../stores/codeStore.js';

  const dispatch = createEventDispatcher();

  let expanded = {};

  function openFile(path, line = null) {
    dispatch('open', { path, line });
  }

  function toggleDir(path) {
    expanded = { ...expanded, [path]: !expanded[path] };
  }

  function buildTree(files) {
    const root = { name: '', path: '', children: {}, files: [] };

    for (const file of files || []) {
      const parts = file.path.split('/').filter(Boolean);
      let node = root;
      let acc = [];
      for (let i = 0; i < parts.length - 1; i++) {
        acc.push(parts[i]);
        const key = parts[i];
        const dirPath = acc.join('/');
        if (!node.children[key]) {
          node.children[key] = { name: key, path: dirPath, children: {}, files: [] };
        }
        node = node.children[key];
      }
      node.files.push(file);
    }

    return root;
  }

  $: tree = buildTree($fileTree);

  // Expand parents of the active file (only when needed)
  $: if ($activeFile) {
    const parts = $activeFile.split('/');
    const paths = [];
    let acc = [];
    for (let i = 0; i < parts.length - 1; i++) {
      acc.push(parts[i]);
      paths.push(acc.join('/'));
    }
    if (paths.some((p) => !expanded[p])) {
      const next = { ...expanded };
      for (const p of paths) next[p] = true;
      expanded = next;
    }
  }
</script>

<section class="file-tree">
  <header>
    <h2>Files</h2>
    <span>{$fileTree.length}</span>
  </header>

  <div class="list">
    {#if $fileTree.length === 0}
      <p class="empty">No files yet</p>
    {:else}
      {@render dirNode(tree, 0)}
    {/if}
  </div>
</section>

{#snippet dirNode(node, depth)}
  {#each Object.values(node.children).sort((a, b) => a.name.localeCompare(b.name)) as child}
    <button
      type="button"
      class="dir"
      style="padding-left: {10 + depth * 12}px"
      on:click={() => toggleDir(child.path)}
    >
      <span class="chevron">{expanded[child.path] ? '▾' : '▸'}</span>
      <span>{child.name}</span>
    </button>
    {#if expanded[child.path]}
      {@render dirNode(child, depth + 1)}
    {/if}
  {/each}

  {#each node.files.sort((a, b) => a.path.localeCompare(b.path)) as file}
    {@const name = file.path.split('/').pop()}
    <button
      type="button"
      class="file"
      class:active={$activeFile === file.path}
      style="padding-left: {10 + depth * 12}px"
      title={file.path}
      on:click={() => openFile(file.path)}
    >
      {name}
    </button>
    {#if $activeFile === file.path}
      <div class="chunks" style="padding-left: {22 + depth * 12}px">
        {#each file.chunks as chunk}
          <button type="button" class="chunk" on:click={() => openFile(file.path, chunk.start_line)}>
            <span>{chunk.name}</span>
            <span class="meta">L{chunk.start_line}</span>
          </button>
        {/each}
      </div>
    {/if}
  {/each}
{/snippet}

<style>
  .file-tree {
    height: 100%;
    display: flex;
    flex-direction: column;
    min-height: 0;
    background: rgba(27, 30, 23, 0.9);
    border-radius: 18px;
    box-shadow: inset 0 0 0 1px var(--hairline);
    overflow: hidden;
  }

  header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 12px 14px;
    border-bottom: 1px solid var(--hairline);
  }

  h2 {
    font-size: 11px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-muted);
  }

  header span {
    font-size: 11px;
    color: var(--fg-faint);
  }

  .list {
    flex: 1;
    overflow: auto;
    padding: 8px;
  }

  .dir,
  .file,
  .chunk {
    width: 100%;
    text-align: left;
    border: none;
    background: transparent;
    color: var(--fg-secondary);
    font: inherit;
    cursor: pointer;
    border-radius: 8px;
  }

  .dir,
  .file {
    display: flex;
    align-items: center;
    gap: 6px;
    padding-top: 6px;
    padding-bottom: 6px;
    padding-right: 10px;
    font-size: 12px;
    font-family: 'IBM Plex Mono', ui-monospace, monospace;
  }

  .chevron {
    width: 10px;
    color: var(--fg-faint);
    flex: 0 0 auto;
  }

  .dir:hover,
  .file:hover,
  .chunk:hover {
    background: rgba(238, 241, 230, 0.05);
    color: var(--fg-primary);
  }

  .file.active {
    background: rgba(126, 168, 92, 0.16);
    color: var(--fg-primary);
  }

  .chunks {
    padding-bottom: 6px;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }

  .chunk {
    display: flex;
    justify-content: space-between;
    gap: 8px;
    padding: 4px 8px;
    font-size: 11px;
  }

  .meta {
    color: var(--fg-faint);
    font-variant-numeric: tabular-nums;
  }

  .empty {
    padding: 12px;
    color: var(--fg-faint);
    font-size: 12px;
  }
</style>
