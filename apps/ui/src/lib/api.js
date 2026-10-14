const API_BASE = '/api';
const WS_BASE = '/ws';

class ApiClient {
  constructor() {
    this.ws = null;
    this.clientId = null;
    this._handlers = { onMessage: null, onClose: null, onError: null };
  }

  async request(endpoint, options = {}) {
    const response = await fetch(`${API_BASE}${endpoint}`, {
      headers: {
        'Content-Type': 'application/json',
        ...options.headers
      },
      ...options
    });

    if (!response.ok) {
      const error = await response.json().catch(() => ({ detail: 'Request failed' }));
      throw new Error(error.detail || `HTTP ${response.status}`);
    }

    return response.json();
  }

  async indexRepository(payload) {
    return this.request('/index', {
      method: 'POST',
      body: JSON.stringify(payload)
    });
  }

  async query(payload) {
    return this.request('/query', {
      method: 'POST',
      body: JSON.stringify(payload)
    });
  }

  async getModels() {
    return this.request('/models');
  }

  async getRepoTree(repoId) {
    return this.request(`/repos/${encodeURIComponent(repoId)}/tree`);
  }

  async getRepoFile(repoId, path, startLine = null) {
    const params = new URLSearchParams({ path });
    if (startLine != null) params.set('start_line', String(startLine));
    return this.request(`/repos/${encodeURIComponent(repoId)}/file?${params}`);
  }

  connectWebSocket(onMessage, onClose, onError) {
    this._handlers = { onMessage, onClose, onError };
    this.clientId = crypto.randomUUID();

    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}${WS_BASE}/index?client_id=${this.clientId}`;

    this.ws = new WebSocket(wsUrl);

    this.ws.onopen = () => {
      console.log('WebSocket connected', this.clientId);
    };

    this.ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.type === 'connected' && data.client_id) {
          this.clientId = data.client_id;
        }
        onMessage?.(data);
      } catch (e) {
        console.error('Failed to parse WS message:', e);
      }
    };

    this.ws.onclose = () => {
      onClose?.();
    };

    this.ws.onerror = (error) => {
      console.error('WebSocket error:', error);
      onError?.(error);
    };

    return this.clientId;
  }

  disconnect() {
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
  }
}

export const api = new ApiClient();
