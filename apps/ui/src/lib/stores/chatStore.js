import { writable, derived } from 'svelte/store';

export const messages = writable([]);
export const isStreaming = writable(false);
export const currentQuery = writable('');

let seq = 0;

function nextId(prefix) {
  seq += 1;
  return `${prefix}-${Date.now()}-${seq}-${Math.random().toString(36).slice(2, 8)}`;
}

export function addUserMessage(content) {
  const id = nextId('user');
  messages.update((msgs) => [
    ...msgs,
    {
      id,
      role: 'user',
      content,
      timestamp: new Date().toISOString()
    }
  ]);
  return id;
}

export function addAssistantMessage() {
  const id = nextId('assistant');
  messages.update((msgs) => [
    ...msgs,
    {
      id,
      role: 'assistant',
      content: '',
      sources: [],
      timestamp: new Date().toISOString()
    }
  ]);
  return id;
}

export function appendToAssistant(id, chunk) {
  messages.update((msgs) =>
    msgs.map((m) =>
      m.id === id && m.role === 'assistant'
        ? { ...m, content: m.content + chunk }
        : m
    )
  );
}

export function setAssistantSources(id, sources) {
  messages.update((msgs) =>
    msgs.map((m) =>
      m.id === id && m.role === 'assistant' ? { ...m, sources } : m
    )
  );
}

export function setStreaming(streaming) {
  isStreaming.set(streaming);
}

export function clearChat() {
  messages.set([]);
  isStreaming.set(false);
  currentQuery.set('');
}

export const lastMessage = derived(
  messages,
  ($messages) => $messages[$messages.length - 1] || null
);
export const messageCount = derived(messages, ($messages) => $messages.length);
