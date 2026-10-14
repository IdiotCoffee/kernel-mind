import { writable } from 'svelte/store';
import { api } from '../api.js';

export const fileTree = writable([]);
export const activeFile = writable(null);
export const fileContent = writable('');
export const highlightLine = writable(null);
export const codeLoading = writable(false);

export async function loadFileTree(repoId) {
  if (!repoId) {
    fileTree.set([]);
    return;
  }
  const data = await api.getRepoTree(repoId);
  fileTree.set(data.files || []);
}

export async function openSource(repoId, path, line = null) {
  if (!repoId || !path) return;
  codeLoading.set(true);
  try {
    const data = await api.getRepoFile(repoId, path, line);
    activeFile.set(path);
    fileContent.set(data.content || '');
    highlightLine.set(line || data.highlight_line || null);
  } finally {
    codeLoading.set(false);
  }
}

export function clearCodeView() {
  fileTree.set([]);
  activeFile.set(null);
  fileContent.set('');
  highlightLine.set(null);
}
