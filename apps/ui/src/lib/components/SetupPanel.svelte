<script>
  import { createEventDispatcher, onMount } from 'svelte';
  import { api } from '../api.js';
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

  const staticModels = {
    openai: ['gpt-6-luna', 'gpt-4o', 'gpt-4o-mini', 'gpt-3.5-turbo'],
    sarvam: ['sarvam-105b']
  };

  const defaultModels = {
    openai: 'gpt-6-luna',
    sarvam: 'sarvam-105b'
  };

  let apiKeyInput = '';
  let modelsByProvider = { ollama: [], ...staticModels };
  let ollamaHint = '';
  let ollamaReady = false;

  $: availableModels = $provider ? modelsByProvider[$provider] || [] : [];
  $: ollamaBlocked = $provider === 'ollama' && !ollamaReady;
  $: canSubmit = $canStartIndexing && !ollamaBlocked;

  onMount(async () => {
    try {
      const data = await api.getModels();
      if (data?.providers) {
        modelsByProvider = {
          ollama: data.providers.ollama || [],
          openai: data.providers.openai || staticModels.openai,
          sarvam: data.providers.sarvam || staticModels.sarvam
        };
        ollamaReady = data.ollama_reachable === true && (data.providers.ollama || []).length > 0;
        if (!ollamaReady) {
          ollamaHint =
            data.ollama_error ||
            'Ollama models cannot be found. Start with: OLLAMA_HOST=0.0.0.0 ollama serve';
        } else {
          ollamaHint = 'Models from your local Ollama';
        }
      }
    } catch {
      ollamaReady = false;
      modelsByProvider = { ollama: [], ...staticModels };
      ollamaHint = 'Ollama models cannot be found (API unreachable)';
    }
  });

  function selectProvider(id) {
    provider.set(id);
    const options = modelsByProvider[id] || [];
    const preferred = defaultModels[id];
    model.set(options.includes(preferred) ? preferred : options[0] || '');
    if (id === 'ollama') {
      apiKey.set('');
      apiKeyInput = '';
    }
  }

  function handleSubmit(e) {
    e.preventDefault();
    if (!canSubmit) return;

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
    <button class="start-btn" type="submit" disabled={!canSubmit}>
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

    {#if $provider && availableModels.length}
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

  {#if $provider === 'ollama' && ollamaHint}
    <p class="hint fade-in" class:error={!ollamaReady}>{ollamaHint}</p>
  {/if}

  {#if $needsApiKey}
    <div class="key-block fade-in">
      <input
        class="key-input"
        type="password"
        bind:value={apiKeyInput}
        on:input={() => apiKey.set(apiKeyInput.trim())}
        placeholder="{$provider} API key"
        disabled={$isIndexing}
        autocomplete="off"
      />
      <p class="hint">
        Your key stays in this browser session and is only used by your local Kernel Mind
        instance to call {$provider}. It is not saved to disk.
      </p>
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
    width: 100%;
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

  .key-block {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  .hint {
    margin: 0;
    text-align: center;
    font-size: 12px;
    line-height: 1.4;
    color: var(--fg-muted);
  }

  .hint.error {
    color: #c45c5c;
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
