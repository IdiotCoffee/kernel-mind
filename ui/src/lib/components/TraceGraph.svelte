<script>
  import { createEventDispatcher } from 'svelte';
  import { traceNodes, traceEdges, traceIsolates } from '../stores/traceStore.js';
  import { onMount, onDestroy } from 'svelte';
  import cytoscape from 'cytoscape';
  import dagre from 'cytoscape-dagre';

  cytoscape.use(dagre);

  const dispatch = createEventDispatcher();

  let cy = null;
  let container;
  let initialized = false;

  function initializeGraph() {
    if (initialized || !container) return;

    cy = cytoscape({
      container,
      elements: [...$traceNodes, ...$traceEdges],
      style: [
        {
          selector: 'node',
          style: {
            label: 'data(label)',
            'font-size': '11px',
            'font-family': 'IBM Plex Mono, ui-monospace, monospace',
            'font-weight': 500,
            color: '#d7dccb',
            'text-valign': 'center',
            'text-halign': 'center',
            'background-color': '#1f241b',
            'border-width': 1,
            'border-color': '#3d4535',
            shape: 'round-rectangle',
            width: 'label',
            height: 'label',
            padding: '10px 14px',
            'overlay-opacity': 0
          }
        },
        {
          selector: 'node.depth-0',
          style: {
            'border-color': '#8fb56a',
            'background-color': '#24301c',
            color: '#e8f0dc'
          }
        },
        {
          selector: 'node.depth-1',
          style: {
            'border-color': '#6f8f55',
            'background-color': '#1f281a'
          }
        },
        {
          selector: 'node.depth-2, node.depth-3',
          style: {
            'border-color': '#4d5744',
            'background-color': '#1a1f16',
            color: '#aeb6a0'
          }
        },
        {
          selector: 'node:selected',
          style: {
            'border-color': '#c2d6a6',
            'border-width': 1.5,
            'background-color': '#2b3622'
          }
        },
        {
          selector: 'edge',
          style: {
            width: 1,
            'line-color': '#4a5340',
            'target-arrow-shape': 'triangle',
            'target-arrow-color': '#4a5340',
            'arrow-scale': 0.8,
            'curve-style': 'bezier',
            opacity: 0.85
          }
        }
      ],
      layout: {
        name: 'dagre',
        rankDir: 'TB', // portrait / top-down call flow
        rankSep: 90,
        nodeSep: 28,
        edgeSep: 12,
        animate: false,
        fit: true,
        padding: 20
      },
      minZoom: 0.35,
      maxZoom: 2.5,
      wheelSensitivity: 0.25
    });

    cy.on('tap', 'node', (evt) => {
      const data = evt.target.data();
      if (data.file) {
        dispatch('open', {
          path: data.file,
          line: data.start_line || null,
          fqn: data.fullLabel || data.id
        });
      }
    });

    initialized = true;
  }

  function updateGraph() {
    if (!cy) {
      initializeGraph();
      return;
    }

    cy.elements().remove();
    cy.add([...$traceNodes, ...$traceEdges]);
    cy.layout({
      name: 'dagre',
      rankDir: 'TB',
      rankSep: 90,
      nodeSep: 28,
      edgeSep: 12,
      animate: true,
      animationDuration: 350,
      fit: true,
      padding: 20
    }).run();
  }

  $: if (initialized) {
    $traceNodes;
    $traceEdges;
    updateGraph();
  }

  onMount(() => {
    initializeGraph();
    updateGraph();
  });

  onDestroy(() => {
    if (cy) {
      cy.destroy();
      cy = null;
      initialized = false;
    }
  });
</script>

<div class="trace-container">
  <div class="trace-header">
    <span class="trace-title">Reasoning Trace</span>
    <div class="trace-stats">
      <span>{$traceNodes.length} nodes</span>
      <span>{$traceEdges.length} edges</span>
    </div>
  </div>
  <div class="trace-graph" bind:this={container}></div>
  {#if $traceNodes.length === 0 && $traceIsolates.length === 0}
    <div class="empty">Ask a question to populate the call graph</div>
  {/if}
  {#if $traceIsolates.length}
    <div class="isolates">
      <span class="isolates-label">Also relevant</span>
      {#each $traceIsolates as node}
        <button
          type="button"
          class="iso"
          title={node.fqn}
          on:click={() =>
            node.file &&
            dispatch('open', {
              path: node.file,
              line: node.start_line || null,
              fqn: node.fqn
            })}
        >
          {node.fqn?.split('.').pop()}
        </button>
      {/each}
    </div>
  {/if}
</div>

<style>
  .empty {
    position: absolute;
    inset: 46px 0 56px;
    display: grid;
    place-items: center;
    color: var(--fg-faint);
    font-size: 12px;
    pointer-events: none;
  }

  .trace-container {
    position: relative;
    display: flex;
    flex-direction: column;
  }

  .trace-graph {
    flex: 1;
    min-height: 0;
  }

  .isolates {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
    padding: 10px 12px;
    border-top: 1px solid var(--hairline);
  }

  .isolates-label {
    font-size: 10px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-faint);
    margin-right: 4px;
  }

  .iso {
    border: none;
    background: rgba(238, 241, 230, 0.05);
    color: var(--fg-secondary);
    border-radius: 999px;
    padding: 4px 10px;
    font: inherit;
    font-size: 11px;
    font-family: 'IBM Plex Mono', ui-monospace, monospace;
    cursor: pointer;
  }

  .iso:hover {
    color: var(--accent-ink);
    background: var(--accent);
  }
</style>
