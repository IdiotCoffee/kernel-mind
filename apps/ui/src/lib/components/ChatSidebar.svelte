<script>
  import { marked } from 'marked';
  import {
    messages,
    isStreaming,
    addUserMessage,
    addAssistantMessage,
    appendToAssistant,
    setAssistantSources,
    setStreaming,
    clearChat
  } from '../stores/chatStore.js';
  import { api } from '../api.js';
  import { provider, model, apiKey, currentRepo, reasoningEffort } from '../stores/repoStore.js';
  import { updateTrace } from '../stores/traceStore.js';
  import { createEventDispatcher } from 'svelte';

  const dispatch = createEventDispatcher();

  let query = '';
  let textarea;
  let messagesEnd;

  marked.setOptions({ breaks: true });

  function scrollToBottom() {
    messagesEnd?.scrollIntoView({ behavior: 'smooth' });
  }

  function sendMessage() {
    const text = query.trim();
    if (!text || $isStreaming || !$currentRepo) return;

    addUserMessage(text);
    query = '';
    textarea?.focus();

    const assistantId = addAssistantMessage();
    setStreaming(true);

    api
      .query({
        query: text,
        provider: $provider,
        model: $model,
        reasoning_effort: $reasoningEffort,
        api_key: $apiKey || null,
        repo_id: $currentRepo
      })
      .then((response) => {
        const fullAnswer = response.answer || 'No answer received';
        const sources = response.sources || [];
        if (response.trace) updateTrace(response.trace);

        let index = 0;
        const chunkSize = 8;
        const streamInterval = setInterval(() => {
          if (index >= fullAnswer.length) {
            clearInterval(streamInterval);
            setAssistantSources(assistantId, sources);
            setStreaming(false);
            return;
          }
          appendToAssistant(assistantId, fullAnswer.slice(index, index + chunkSize));
          index += chunkSize;
          scrollToBottom();
        }, 8);
      })
      .catch((error) => {
        appendToAssistant(assistantId, 'Error: ' + error.message);
        setStreaming(false);
      });
  }

  function handleKeyDown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  }

  function handleContentClick(e) {
    const a = e.target.closest('a');
    if (!a) return;
    const href = a.getAttribute('href') || '';
    if (href.startsWith('source://')) {
      e.preventDefault();
      const raw = href.replace('source://', '');
      const [path, hash] = raw.split('#');
      const line = hash?.startsWith('L') ? Number(hash.slice(1)) : null;
      dispatch('open', { path, line });
    }
  }

  function renderMarkdown(content) {
    // Source badges below the bubble are canonical — drop any markdown Sources block
    const cleaned = (content || '').replace(/\n+##\s*Sources\b[\s\S]*$/i, '').trim();
    return marked.parse(cleaned);
  }
</script>

<aside class="chat-float">
  <header>
    <div>
      <h2>Chat</h2>
      <span>{$provider} / {$model}</span>
    </div>
    <div class="header-actions">
      {#if $provider === 'openai' && $model === 'gpt-6-luna'}
        <label class="effort-control">
          <span>Reasoning</span>
          <select bind:value={$reasoningEffort} disabled={$isStreaming} aria-label="Reasoning effort">
            <option value="low">Low</option>
            <option value="medium">Medium</option>
            <option value="high">High</option>
            <option value="xhigh">Very high</option>
            <option value="max">Max</option>
          </select>
        </label>
      {/if}
      <button type="button" on:click={clearChat} disabled={$isStreaming}>Clear</button>
    </div>
  </header>

  <div class="messages" role="log" on:click={handleContentClick} on:keydown={() => {}}>
    {#each $messages as msg}
      <div class="message {msg.role}">
        {#if msg.role === 'assistant' && !msg.content && $isStreaming}
          <div class="bubble typing" aria-label="Assistant is typing">
            <span></span><span></span><span></span>
          </div>
        {:else}
          <div class="bubble">
            {#if msg.role === 'assistant'}
              {@html renderMarkdown(msg.content)}
            {:else}
              {msg.content}
            {/if}
          </div>
        {/if}
        {#if msg.sources?.length}
          <div class="sources">
            {#each msg.sources.slice(0, 8) as src}
              <button
                type="button"
                on:click={() =>
                  dispatch('open', {
                    path: src.file,
                    line: src.start_line || null
                  })}
              >
                {src.file}:{src.lines}
              </button>
            {/each}
          </div>
        {/if}
      </div>
    {:else}
      <p class="empty">Ask anything about the indexed repository.</p>
    {/each}
    <div bind:this={messagesEnd}></div>
  </div>

  <div class="composer">
    <textarea
      bind:value={query}
      bind:this={textarea}
      rows="2"
      placeholder="Ask about the repository…"
      on:keydown={handleKeyDown}
      disabled={$isStreaming}
    ></textarea>
    <button type="button" class="send" on:click={sendMessage} disabled={!query.trim() || $isStreaming}>
      Send
    </button>
  </div>
</aside>

<style>
  .chat-float {
    width: 100%;
    height: 100%;
    display: flex;
    flex-direction: column;
    background: rgba(24, 27, 20, 0.94);
    border-radius: 22px;
    box-shadow:
      0 24px 60px rgba(0, 0, 0, 0.45),
      inset 0 0 0 1px var(--hairline);
    backdrop-filter: blur(10px);
    overflow: hidden;
  }

  header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 14px 16px;
    border-bottom: 1px solid var(--hairline);
  }

  h2 {
    font-size: 12px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--fg-muted);
  }

  header span {
    display: block;
    margin-top: 4px;
    font-size: 12px;
    color: var(--fg-secondary);
  }

  .header-actions {
    display: flex;
    align-items: center;
    gap: 10px;
  }

  .effort-control {
    display: flex;
    align-items: center;
    gap: 6px;
    color: var(--fg-muted);
    font-size: 11px;
  }

  .effort-control select {
    border: 1px solid var(--hairline);
    border-radius: 8px;
    background: var(--surface);
    color: var(--fg-primary);
    padding: 5px 7px;
    font: inherit;
  }

  header button {
    border: none;
    background: transparent;
    color: var(--fg-muted);
    font: inherit;
    font-size: 12px;
    cursor: pointer;
  }

  .messages {
    flex: 1;
    overflow: auto;
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
    min-height: 0;
  }

  .empty {
    color: var(--fg-faint);
    font-size: 13px;
  }

  .message {
    display: flex;
    flex-direction: column;
    gap: 6px;
    max-width: 100%;
  }

  .message.user {
    align-self: flex-end;
    max-width: 90%;
  }

  .message.assistant {
    align-self: flex-start;
    max-width: 100%;
  }

  .bubble {
    padding: 12px 14px;
    border-radius: 16px;
    font-size: 13.5px;
    line-height: 1.55;
    overflow-wrap: anywhere;
    word-break: break-word;
    width: fit-content;
    max-width: 100%;
  }

  .bubble.typing {
    display: inline-flex;
    gap: 5px;
    align-items: center;
    padding: 10px 14px;
    min-height: 0;
  }

  .bubble.typing span {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--fg-muted);
    animation: blink 1.2s infinite ease-in-out;
  }

  .bubble.typing span:nth-child(2) {
    animation-delay: 0.15s;
  }

  .bubble.typing span:nth-child(3) {
    animation-delay: 0.3s;
  }

  @keyframes blink {
    0%,
    80%,
    100% {
      opacity: 0.25;
      transform: translateY(0);
    }
    40% {
      opacity: 1;
      transform: translateY(-2px);
    }
  }

  .bubble :global(pre),
  .bubble :global(code) {
    white-space: pre-wrap;
    word-break: break-word;
    overflow-wrap: anywhere;
    max-width: 100%;
  }

  .bubble :global(pre) {
    overflow-x: auto;
    background: rgba(0, 0, 0, 0.25);
    padding: 8px 10px;
    border-radius: 8px;
  }

  .bubble :global(a) {
    color: var(--accent);
  }

  .user .bubble {
    background: var(--accent);
    color: var(--accent-ink);
    border-bottom-right-radius: 4px;
  }

  .assistant .bubble {
    background: rgba(238, 241, 230, 0.04);
    box-shadow: inset 0 0 0 1px var(--hairline);
    border-bottom-left-radius: 4px;
    color: var(--fg-primary);
  }

  .sources {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }

  .sources button {
    border: none;
    background: rgba(238, 241, 230, 0.05);
    color: var(--fg-muted);
    border-radius: 999px;
    padding: 4px 8px;
    font: inherit;
    font-size: 11px;
    cursor: pointer;
  }

  .sources button:hover {
    color: var(--accent);
  }

  .composer {
    display: flex;
    gap: 10px;
    padding: 12px;
    border-top: 1px solid var(--hairline);
  }

  textarea {
    flex: 1;
    resize: none;
    border: none;
    outline: none;
    border-radius: 14px;
    padding: 12px 14px;
    background: rgba(0, 0, 0, 0.22);
    color: var(--fg-primary);
    font: inherit;
    box-shadow: inset 0 0 0 1px var(--hairline);
  }

  .send {
    align-self: flex-end;
    border: none;
    background: var(--accent);
    color: var(--accent-ink);
    border-radius: 999px;
    padding: 10px 16px;
    font: inherit;
    font-weight: 600;
    cursor: pointer;
  }

  .send:disabled,
  header button:disabled {
    opacity: 0.4;
    cursor: not-allowed;
  }
</style>
