<script>
  import { createEventDispatcher } from 'svelte';
  import {
    repoUrl,
    provider,
    model,
    apiKey,
    needsApiKey,
    isIndexing,
    canStartIndexing
  } from '../stores/repoStore.js';

  const dispatch = createEventDispatcher();

  const providers = [
    { id: 'ollama', label: 'Ollama' },
    { id: 'openai', label: 'OpenAI' },
    { id: 'sarvam', label: 'Sarvam' }
  ];

  const modelsByProvider = {
    ollama: ['llama3.1', 'codellama', 'mistral', 'deepseek-coder'],
    openai: ['gpt-4o', 'gpt-4o-mini', 'gpt-3.5-turbo'],
    sarvam: ['sarvam-105b']
  };

  const defaultModels = {
    ollama: 'llama3.1',
    openai: 'gpt-4o-mini',
    sarvam: 'sarvam-105b'
  };

  let apiKeyInput = '';

  $: availableModels = $provider ? modelsByProvider[$provider] || [] : [];

  function selectProvider(id) {
    provider.set(id);
    model.set(defaultModels[id] || '');
    if (id === 'ollama') {
      apiKey.set('');
      apiKeyInput = '';
    }
  }

  function handleSubmit(e) {
    e.preventDefault();
    if (!$canStartIndexing) return;

    if ($needsApiKey && apiKeyInput.trim() && apiKeyInput !== $apiKey) {
      apiKey.set(apiKeyInput.trim());
    }

    const url =
      $repoUrl.trim() || 'https://github.com/fastapi/full-stack-fastapi-template';
    dispatch('startindexing', { repoUrl: url });
  }
</script>

<form class="setup" on:submit={handleSubmit}>
  <div class="brand">Kernel Mind</div>

  <div class="row primary-row">
    <input
      class="repo-input"
      bind:value={$repoUrl}
      placeholder="Leave empty for fastapi/full-stack-fastapi-template"
      disabled={$isIndexing}
      autocomplete="off"
    />
    <button class="start-btn" type="submit" disabled={!$canStartIndexing}>
      {$isIndexing ? 'Indexing…' : 'Start indexing'}
    </button>
  </div>

  <div class="row provider-row">
    <div class="provider-pills" role="radiogroup" aria-label="LLM provider">
      {#each providers as p}
        <button
          type="button"
          class="pill"
          class:active={$provider === p.id}
          aria-pressed={$provider === p.id}
          disabled={$isIndexing}
          on:click={() => selectProvider(p.id)}
        >
          {p.label}
        </button>
      {/each}
    </div>

    {#if $provider}
      <select
        class="model-select fade-in"
        bind:value={$model}
        disabled={$isIndexing}
        on:change={(e) => model.set(e.currentTarget.value)}
      >
        {#each availableModels as m}
          <option value={m}>{m}</option>
        {/each}
      </select>
    {/if}
  </div>

  {#if $needsApiKey}
    <div class="row fade-in">
      <input
        class="key-input"
        type="password"
        bind:value={apiKeyInput}
        on:input={() => apiKey.set(apiKeyInput.trim())}
        placeholder="{$provider} API key"
        disabled={$isIndexing}
        autocomplete="off"
      />
    </div>
  {/if}
</form>

<style>
  .setup {
    width: min(720px, 92vw);
    display: flex;
    flex-direction: column;
    gap: 18px;
    align-items: stretch;
  }

  .brand {
    font-family: 'Instrument Serif', 'Times New Roman', serif;
    font-size: 2rem;
    letter-spacing: -0.03em;
    color: var(--fg-primary);
    text-align: center;
    margin-bottom: 4px;
  }

  .row {
    display: flex;
    gap: 12px;
    align-items: center;
    justify-content: center;
    flex-wrap: wrap;
  }

  .primary-row {
    flex-wrap: nowrap;
  }

  .repo-input,
  .key-input {
    flex: 1;
    min-width: 0;
    border: none;
    outline: none;
    background: var(--surface);
    color: var(--fg-primary);
    border-radius: 999px;
    padding: 14px 20px;
    font: inherit;
    font-size: 15px;
    box-shadow: inset 0 0 0 1px var(--hairline);
  }

  .repo-input::placeholder,
  .key-input::placeholder {
    color: var(--fg-muted);
  }

  .repo-input:focus,
  .key-input:focus {
    box-shadow: inset 0 0 0 1px var(--accent), 0 0 0 4px var(--accent-soft);
  }

  .start-btn {
    border: none;
    border-radius: 999px;
    padding: 14px 22px;
    background: var(--accent);
    color: var(--accent-ink);
    font: inherit;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
    transition: opacity 0.2s, transform 0.2s;
  }

  .start-btn:hover:not(:disabled) {
    transform: translateY(-1px);
  }

  .start-btn:disabled {
    opacity: 0.4;
    cursor: not-allowed;
  }

  .provider-pills {
    display: flex;
    gap: 8px;
  }

  .pill {
    border: none;
    background: transparent;
    color: var(--fg-muted);
    padding: 8px 14px;
    border-radius: 999px;
    font: inherit;
    font-size: 13px;
    letter-spacing: 0.02em;
    cursor: pointer;
    transition: color 0.2s, background 0.2s;
  }

  .pill:hover:not(:disabled) {
    color: var(--fg-primary);
    background: var(--surface);
  }

  .pill.active {
    color: var(--fg-primary);
    background: var(--surface);
    box-shadow: inset 0 0 0 1px var(--hairline);
  }

  .model-select {
    border: none;
    outline: none;
    background: var(--surface);
    color: var(--fg-primary);
    border-radius: 999px;
    padding: 8px 14px;
    font: inherit;
    font-size: 13px;
    box-shadow: inset 0 0 0 1px var(--hairline);
    cursor: pointer;
  }

  .fade-in {
    animation: fadeSlide 0.35s ease;
  }

  @keyframes fadeSlide {
    from {
      opacity: 0;
      transform: translateX(-6px);
    }
    to {
      opacity: 1;
      transform: translateX(0);
    }
  }

  @media (max-width: 640px) {
    .primary-row {
      flex-direction: column;
    }
    .repo-input,
    .start-btn,
    .key-input {
      width: 100%;
    }
  }
</style>
