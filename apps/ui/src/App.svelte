<script>
  import { get } from 'svelte/store';
  import SetupPanel from './lib/components/SetupPanel.svelte';
  import ProgressLog from './lib/components/ProgressLog.svelte';
  import ChatSidebar from './lib/components/ChatSidebar.svelte';
  import TraceGraph from './lib/components/TraceGraph.svelte';
  import RepoInfo from './lib/components/RepoInfo.svelte';
  import FileTree from './lib/components/FileTree.svelte';
  import CodeViewer from './lib/components/CodeViewer.svelte';
  import {
    provider,
    model,
    apiKey,
    isIndexing,
    currentRepo,
    repoSummary,
    phase,
    repoIndexed,
    resetRepoStore
  } from './lib/stores/repoStore.js';
  import {
    clearProgress,
    addProgressLine,
    setProgressPercent
  } from './lib/stores/progressStore.js';
  import { clearChat } from './lib/stores/chatStore.js';
  import { clearTrace, updateTrace } from './lib/stores/traceStore.js';
  import { clearCodeView, loadFileTree, openSource } from './lib/stores/codeStore.js';
  import { api } from './lib/api.js';

  let indexingError = null;

  async function handleStartIndexing(e) {
    const url = e.detail.repoUrl;
    indexingError = null;
    clearProgress();
    clearChat();
    clearTrace();
    clearCodeView();
    isIndexing.set(true);
    phase.set('indexing');

    const clientId = api.connectWebSocket(
      (data) => handleWsMessage(data),
      () => {},
      (err) => console.error('WS error:', err)
    );

    await new Promise((r) => setTimeout(r, 150));

    try {
      const response = await api.indexRepository({
        repo_url: url,
        provider: get(provider),
        model: get(model),
        api_key: get(apiKey) || null,
        client_id: clientId
      });

      if (!response.success) {
        throw new Error(response.error || 'Indexing failed');
      }

      currentRepo.set(response.repo_id);
      repoSummary.set(response.summary);
      repoIndexed.set(true);
      isIndexing.set(false);
      phase.set('ready');
      await loadFileTree(response.repo_id);
    } catch (error) {
      indexingError = error.message;
      addProgressLine('error', error.message);
      isIndexing.set(false);
      phase.set('setup');
    } finally {
      api.disconnect();
    }
  }

  function handleWsMessage(data) {
    if (data.type === 'progress') {
      addProgressLine(data.stage, data.message, data.elapsed);
      if (data.progress != null) setProgressPercent(data.progress);
    } else if (data.type === 'complete') {
      if (data.summary) repoSummary.set(data.summary);
      if (data.repo_id) currentRepo.set(data.repo_id);
    } else if (data.type === 'error') {
      indexingError = data.message;
      addProgressLine('error', data.message);
    } else if (data.type === 'trace') {
      updateTrace(data.trace);
    }
  }

  function handleNewRepo() {
    api.disconnect();
    resetRepoStore();
    clearProgress();
    clearChat();
    clearTrace();
    clearCodeView();
    indexingError = null;
  }

  async function handleOpenSource(e) {
    const { path, line } = e.detail || {};
    const repoId = get(currentRepo);
    if (!repoId || !path) return;
    await openSource(repoId, path, line);
  }
</script>

{#if $phase === 'setup'}
  <main class="setup-screen">
    <SetupPanel on:startindexing={handleStartIndexing} />
    {#if indexingError}
      <p class="error">{indexingError}</p>
    {/if}
  </main>
{:else if $phase === 'indexing'}
  <main class="indexing-screen">
    <ProgressLog />
  </main>
{:else}
  <main class="ready-screen">
    <aside class="left-col">
      <header class="brand">
        <h1>KernelMind</h1>
        <p>code aware repository intelligence</p>
      </header>
      <div class="files-wrap">
        <FileTree on:open={handleOpenSource} />
      </div>
    </aside>

    <section class="code-area">
      <CodeViewer />
    </section>

    <aside class="trace-col">
      <div class="trace-wrap">
        <TraceGraph on:open={handleOpenSource} />
      </div>
      <div class="info-wrap">
        <RepoInfo on:newrepo={handleNewRepo} />
      </div>
    </aside>

    <section class="chat-area">
      <ChatSidebar on:open={handleOpenSource} />
    </section>
  </main>
{/if}

<style>
  .setup-screen {
    min-height: 100vh;
    display: grid;
    place-items: center;
    padding: 32px 16px;
  }

  .error {
    margin-top: 16px;
    color: var(--error);
    text-align: center;
    font-size: 13px;
  }

  .indexing-screen {
    height: 100vh;
    padding: 12px;
  }

  .ready-screen {
    height: 100vh;
    display: grid;
    grid-template-columns: 240px minmax(280px, 1fr) minmax(300px, 0.95fr) 420px;
    grid-template-rows: 1fr;
    gap: 12px;
    padding: 12px;
    min-height: 0;
  }

  .left-col {
    grid-column: 1;
    min-height: 0;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }

  .brand {
    flex: 0 0 auto;
    padding: 4px 4px 2px;
  }

  .brand h1 {
    font-family: 'Instrument Serif', 'Times New Roman', serif;
    font-size: 1.55rem;
    font-weight: 400;
    letter-spacing: -0.03em;
    color: var(--fg-primary);
    line-height: 1.1;
  }

  .brand p {
    margin-top: 4px;
    font-size: 11px;
    letter-spacing: 0.02em;
    color: var(--fg-muted);
  }

  .files-wrap {
    flex: 1;
    min-height: 0;
  }

  .code-area {
    grid-column: 2;
    min-height: 0;
  }

  .trace-col {
    grid-column: 3;
    min-height: 0;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }

  .trace-wrap {
    flex: 1 1 auto;
    min-height: 0;
  }

  .info-wrap {
    flex: 0 0 auto;
  }

  .chat-area {
    grid-column: 4;
    min-height: 0;
    display: flex;
  }

  @media (max-width: 1200px) {
    .ready-screen {
      grid-template-columns: 1fr 1fr;
      grid-template-rows: auto 34vh 34vh auto;
      overflow: auto;
      height: auto;
      min-height: 100vh;
    }
    .left-col { grid-column: 1; grid-row: 1 / span 2; }
    .code-area { grid-column: 2; grid-row: 1 / span 2; }
    .trace-col { grid-column: 1 / 3; grid-row: 3; min-height: 34vh; }
    .chat-area { grid-column: 1 / 3; grid-row: 4; justify-content: center; }
  }
</style>
