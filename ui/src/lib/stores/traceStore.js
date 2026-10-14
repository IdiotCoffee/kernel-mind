import { writable } from 'svelte/store';

export const traceNodes = writable([]);
export const traceEdges = writable([]);
export const traceIsolates = writable([]);

/**
 * Accept { nodes, edges, isolates } from API.
 */
export function updateTrace(trace) {
  const payload =
    trace && !Array.isArray(trace)
      ? trace
      : { nodes: Array.isArray(trace) ? trace : [], edges: [], isolates: [] };

  const nodes = (payload.nodes || []).map((node) => ({
    data: {
      id: node.fqn,
      label: shortLabel(node.fqn),
      fullLabel: node.fqn,
      depth: node.depth ?? 0,
      score: node.score || node.final_score || 0,
      type: node.type || 'function',
      file: node.file || null,
      start_line: node.start_line ?? null,
      end_line: node.end_line ?? null,
      code: node.code || null
    },
    classes: `depth-${node.depth ?? 0}`
  }));

  const edges = (payload.edges || [])
    .filter((edge) => edge.source && edge.target && edge.source !== edge.target)
    .map((edge, idx) => ({
      data: {
        id: edge.id || `e-${edge.source}-${edge.target}-${idx}`,
        source: edge.source,
        target: edge.target,
        edge_type: edge.edge_type || 'call'
      },
      classes: 'trace-edge'
    }));

  traceNodes.set(nodes);
  traceEdges.set(edges);
  traceIsolates.set(payload.isolates || []);
}

export function clearTrace() {
  traceNodes.set([]);
  traceEdges.set([]);
  traceIsolates.set([]);
}

function shortLabel(fqn) {
  if (!fqn) return '';
  const parts = fqn.split('.');
  return parts[parts.length - 1] || fqn;
}
