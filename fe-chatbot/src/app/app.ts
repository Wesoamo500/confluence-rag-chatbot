
import { CommonModule } from '@angular/common';
import { Component, computed, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { DomSanitizer, SafeHtml } from '@angular/platform-browser';

type Panel = 'sources' | 'ingest' | 'settings';
type Role = 'user' | 'assistant' | 'system';
type Feedback = 'helpful' | 'not-helpful';

interface Citation {
  title: string;
  url?: string;
  space_key?: string;
  page_id?: string;
  chunk_id?: string;
  score?: number;
  excerpt?: string;
}

interface ChatResponse {
  answer: string;
  citations: Citation[];
  conversation_id: string;
  query_id: string;
}

interface ChatMessage {
  id: string;
  role: Role;
  content: string;
  createdAt: string;
  citations?: Citation[];
  queryId?: string;
  latencyMs?: number;
  feedback?: Feedback;
}

interface Conversation {
  id: string;
  title: string;
  createdAt: string;
  updatedAt: string;
  messages: ChatMessage[];
}

interface Toast {
  id: string;
  tone: 'success' | 'error' | 'info';
  message: string;
}

interface HealthResponse {
  status: string;
  checks: Record<string, string>;
}

interface IngestResponse {
  processed_pages?: number;
  processed_chunks?: number;
  skipped_pages?: number;
  deleted_pages?: number;
  sync_scope?: string;
  status?: string;
  message?: string;
}

const STORAGE_KEY = 'dodokpo-rag-chatbot-state-v1';
const DEFAULT_API_BASE = 'http://127.0.0.1:8000/api';

@Component({
  selector: 'app-root',
  imports: [CommonModule, FormsModule],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App {
  readonly apiBase = signal(DEFAULT_API_BASE);
  readonly spaceFilter = signal('');
  readonly draft = signal('');
  readonly isSending = signal(false);
  readonly streamingContent = signal('');
  readonly isCheckingHealth = signal(false);
  readonly isIngesting = signal(false);
  readonly health = signal<HealthResponse | null>(null);
  readonly toasts = signal<Toast[]>([]);
  readonly conversations = signal<Conversation[]>([]);
  readonly activeConversationId = signal('');
  readonly activePanel = signal<Panel>('sources');
  readonly ingestSpace = signal('');
  readonly creatorAccountId = signal('');
  readonly creatorSpaces = signal('');
  readonly includeArchivedSpaces = signal(false);

  readonly quickPrompts = [
    ['Summarize a space', 'Summarize the most important decisions and open tasks in this Confluence space.'],
    ['Find owners', 'Which pages mention owners, responsible teams, or escalation contacts?'],
    ['List risks', 'Find implementation risks, blockers, and dependencies mentioned in the indexed pages.'],
    ['Explain latest context', 'Explain the latest project context using only the available Confluence sources.'],
  ] as const;

  readonly activeConversation = computed(() => {
    const activeId = this.activeConversationId();
    return this.conversations().find((item) => item.id === activeId) ?? this.conversations()[0];
  });

  readonly activeMessages = computed(() => this.activeConversation()?.messages ?? []);
  readonly latestAssistant = computed(() => [...this.activeMessages()].reverse().find((item) => item.role === 'assistant'));
  readonly latestCitations = computed(() => this.latestAssistant()?.citations ?? []);
  readonly totalCitations = computed(() => this.activeMessages().reduce((total, item) => total + (item.citations?.length ?? 0), 0));

  readonly healthTone = computed(() => {
    const health = this.health();
    if (!health) return 'unknown';
    const values = Object.values(health.checks ?? {});
    return health.status === 'ok' && values.every((value) => value === 'ok' || value === 'configured') ? 'healthy' : 'warning';
  });

  readonly healthLabel = computed(() => {
    const health = this.health();
    if (!health) return 'Not checked';
    if (this.healthTone() === 'healthy') return 'Backend ready';
    return health.status === 'ok' ? 'Needs attention' : 'Backend issue';
  });

  constructor(private sanitizer: DomSanitizer) {
    this.restoreState();
    if (!this.activeConversationId()) {
      const conversation = this.createConversation();
      this.conversations.set([conversation]);
      this.activeConversationId.set(conversation.id);
    }
    void this.checkHealth(false);
  }

  setPrompt(prompt: string): void { this.draft.set(prompt); }
  setPanel(panel: Panel): void { this.activePanel.set(panel); }
  setApiBase(value: string): void { this.apiBase.set(value.trim()); this.persistState(); }
  setSpaceFilter(value: string): void { this.spaceFilter.set(value.trim().toUpperCase()); this.persistState(); }
  setIncludeArchivedSpaces(value: boolean): void { this.includeArchivedSpaces.set(value); }
  newConversation(): void {
    const conversation = this.createConversation();
    this.conversations.update((items) => [conversation, ...items]);
    this.activeConversationId.set(conversation.id);
    this.draft.set('');
    this.persistState();
  }

  selectConversation(id: string): void { this.activeConversationId.set(id); this.persistState(); }

  deleteConversation(id: string): void {
    const remaining = this.conversations().filter((item) => item.id !== id);
    if (remaining.length === 0) {
      const conversation = this.createConversation();
      this.conversations.set([conversation]);
      this.activeConversationId.set(conversation.id);
    } else {
      this.conversations.set(remaining);
      if (this.activeConversationId() === id) this.activeConversationId.set(remaining[0].id);
    }
    this.persistState();
  }

  clearConversation(): void {
    const active = this.activeConversation();
    if (!active) return;
    this.updateConversation(active.id, { messages: [], title: 'New chat', updatedAt: new Date().toISOString() });
    this.persistState();
  }

  async sendMessage(): Promise<void> {
    const question = this.draft().trim();
    const conversation = this.activeConversation();
    if (!question || !conversation || this.isSending()) return;

    this.isSending.set(true);
    this.streamingContent.set('');
    this.draft.set('');
    this.appendMessage(conversation.id, {
      id: this.makeId(),
      role: 'user',
      content: question,
      createdAt: new Date().toISOString(),
    });
    this.renameConversation(conversation.id, question);

    const startedAt = performance.now();
    let citations: Citation[] = [];
    let queryId = '';

    try {
      const body: Record<string, string> = { query: question, conversation_id: conversation.id };
      if (this.spaceFilter()) body['space_filter'] = this.spaceFilter();

      const response = await fetch(`${this.normalizedApiBase()}/chat/stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });

      if (!response.ok || !response.body) throw new Error(`Stream request failed with ${response.status}`);

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() ?? '';

        let eventType = '';
        for (const line of lines) {
          if (line.startsWith('event: ')) {
            eventType = line.slice(7).trim();
          } else if (line.startsWith('data: ')) {
            const data = JSON.parse(line.slice(6));
            if (eventType === 'token') {
              this.streamingContent.update((prev) => prev + (data as string));
            } else if (eventType === 'metadata') {
              citations = (data as { citations: Citation[] }).citations ?? [];
              queryId = (data as { query_id: string }).query_id ?? '';
            } else if (eventType === 'error') {
              throw new Error((data as { message: string }).message || 'Streaming error');
            }
          }
        }
      }

      this.appendMessage(conversation.id, {
        id: this.makeId(),
        role: 'assistant',
        content: this.streamingContent(),
        citations,
        queryId,
        latencyMs: Math.round(performance.now() - startedAt),
        createdAt: new Date().toISOString(),
      });
      this.activePanel.set('sources');
      this.persistState();
    } catch (error) {
      const message = this.describeError(error);
      this.appendMessage(conversation.id, { id: this.makeId(), role: 'system', content: message, createdAt: new Date().toISOString() });
      this.toast('error', message);
    } finally {
      this.streamingContent.set('');
      this.isSending.set(false);
    }
  }

  async submitFeedback(message: ChatMessage, helpful: boolean): Promise<void> {
    if (!message.queryId) {
      this.toast('error', 'This answer does not include a query id for feedback.');
      return;
    }
    try {
      await this.post('/feedback', { query_id: message.queryId, helpful });
      this.markFeedback(message.id, helpful ? 'helpful' : 'not-helpful');
      this.toast('success', 'Feedback saved.');
    } catch (error) {
      this.toast('error', this.describeError(error));
    }
  }

  async checkHealth(showToast = true): Promise<void> {
    this.isCheckingHealth.set(true);
    try {
      const health = await this.get<HealthResponse>('/health');
      this.health.set(health);
      if (showToast) this.toast(health.status === 'ok' ? 'success' : 'error', `Health check: ${health.status}`);
    } catch (error) {
      this.health.set({ status: 'error', checks: { backend: this.describeError(error) } });
      if (showToast) this.toast('error', this.describeError(error));
    } finally {
      this.isCheckingHealth.set(false);
    }
  }
  async ingestSpaceNow(): Promise<void> {
    const spaceKey = this.ingestSpace().trim().toUpperCase();
    if (!spaceKey) {
      this.toast('error', 'Enter a Confluence space key first.');
      return;
    }
    await this.runIngestion('/ingest/space', { space_key: spaceKey });
  }

  async ingestCreatorNow(): Promise<void> {
    const spaces = this.creatorSpaces().split(',').map((space) => space.trim().toUpperCase()).filter(Boolean);
    const payload: Record<string, string | string[] | boolean> = { include_archived_spaces: this.includeArchivedSpaces() };
    if (this.creatorAccountId().trim()) payload['creator_account_id'] = this.creatorAccountId().trim();
    if (spaces.length > 0) payload['space_keys'] = spaces;
    await this.runIngestion('/ingest/creator', payload);
  }

  async copyMessage(message: ChatMessage): Promise<void> {
    try {
      await navigator.clipboard.writeText(message.content);
      this.toast('success', 'Copied answer text.');
    } catch {
      this.toast('error', 'Clipboard access is unavailable in this browser.');
    }
  }

  exportConversation(): void {
    const conversation = this.activeConversation();
    if (!conversation) return;
    const content = conversation.messages.map((message) => {
      const citations = message.citations?.length
        ? `\nSources:\n${message.citations.map((citation, index) => `${index + 1}. ${citation.title}${citation.url ? ` - ${citation.url}` : ''}`).join('\n')}`
        : '';
      return `## ${message.role.toUpperCase()} - ${this.formatDate(message.createdAt)}\n\n${message.content}${citations}`;
    }).join('\n\n');
    const blob = new Blob([`# ${conversation.title}\n\n${content}\n`], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${conversation.title.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/(^-|-$)/g, '') || 'rag-chat'}.md`;
    link.click();
    URL.revokeObjectURL(url);
  }

  onComposerKeydown(event: KeyboardEvent): void {
    if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
      event.preventDefault();
      void this.sendMessage();
    }
  }

  renderContent(message: ChatMessage): SafeHtml {
    const base = this.parseMarkdown(message.content);
    if (!message.citations?.length) return this.sanitizer.bypassSecurityTrustHtml(base);
    const html = base.replace(/\[(\d+)\]/g, (_, n) => {
      const idx = parseInt(n, 10) - 1;
      const citation = message.citations?.[idx];
      const href = citation?.url ? ` href="${citation.url}" target="_blank" rel="noreferrer"` : '';
      return `<a class="cite-ref"${href}>[${n}]</a>`;
    });
    return this.sanitizer.bypassSecurityTrustHtml(html);
  }

  private escapeHtml(text: string): string {
    return text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  private parseMarkdown(text: string): string {
    const lines = text.split('\n');
    const output: string[] = [];
    let inList = false;

    for (const raw of lines) {
      const line = raw.trim();
      const bulletMatch = line.match(/^[-*]\s+(.+)$/);
      if (bulletMatch) {
        if (!inList) { output.push('<ul>'); inList = true; }
        output.push(`<li>${this.inlineMarkdown(this.escapeHtml(bulletMatch[1]))}</li>`);
      } else {
        if (inList) { output.push('</ul>'); inList = false; }
        if (line === '') {
          output.push('<br>');
        } else {
          output.push(`<p>${this.inlineMarkdown(this.escapeHtml(line))}</p>`);
        }
      }
    }
    if (inList) output.push('</ul>');
    return output.join('');
  }

  private inlineMarkdown(text: string): string {
    return text
      .replace(/\*\*\*(.+?)\*\*\*/g, '<strong><em>$1</em></strong>')
      .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
      .replace(/\*(.+?)\*/g, '<em>$1</em>')
      .replace(/`(.+?)`/g, '<code>$1</code>');
  }

  trackConversation(_: number, item: Conversation): string { return item.id; }
  trackMessage(_: number, item: ChatMessage): string { return item.id; }
  trackCitation(index: number, item: Citation): string { return item.chunk_id ?? item.page_id ?? item.url ?? `${item.title}-${index}`; }
  trackToast(_: number, item: Toast): string { return item.id; }

  formatDate(value: string): string {
    return new Intl.DateTimeFormat(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' }).format(new Date(value));
  }

  private async runIngestion(path: string, payload: unknown): Promise<void> {
    this.isIngesting.set(true);
    try {
      const response = await this.post<IngestResponse>(path, payload);
      const processed = response.processed_pages ?? response.processed_chunks ?? 0;
      this.toast('success', `Ingestion finished. Processed ${processed} item${processed === 1 ? '' : 's'}.`);
      await this.checkHealth(false);
    } catch (error) {
      this.toast('error', this.describeError(error));
    } finally {
      this.isIngesting.set(false);
    }
  }

  private async get<T>(path: string): Promise<T> {
    return this.parseResponse<T>(await fetch(`${this.normalizedApiBase()}${path}`));
  }

  private async post<T = unknown>(path: string, body: unknown): Promise<T> {
    return this.parseResponse<T>(await fetch(`${this.normalizedApiBase()}${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }));
  }

  private async parseResponse<T>(response: Response): Promise<T> {
    const text = await response.text();
    const payload = text ? JSON.parse(text) : null;
    if (!response.ok) throw new Error(this.extractErrorMessage(payload) || `Request failed with ${response.status}`);
    return payload as T;
  }
  private extractErrorMessage(payload: unknown): string {
    if (!payload || typeof payload !== 'object') return '';
    const detail = (payload as { detail?: unknown }).detail;
    if (typeof detail === 'string') return detail;
    if (detail && typeof detail === 'object') {
      const typed = detail as { message?: unknown; error_code?: unknown; request_id?: unknown };
      const message = typeof typed.message === 'string' ? typed.message : '';
      const code = typeof typed.error_code === 'string' ? typed.error_code : '';
      const requestId = typeof typed.request_id === 'string' ? typed.request_id : '';
      return [message, code ? `Code: ${code}` : '', requestId ? `Request: ${requestId}` : ''].filter(Boolean).join(' ');
    }
    return '';
  }

  private normalizedApiBase(): string {
    return (this.apiBase().trim() || DEFAULT_API_BASE).replace(/\/+$/, '');
  }

  private appendMessage(conversationId: string, message: ChatMessage): void {
    this.conversations.update((conversations) => conversations.map((conversation) => conversation.id === conversationId
      ? { ...conversation, messages: [...conversation.messages, message], updatedAt: new Date().toISOString() }
      : conversation));
    this.persistState();
  }

  private updateConversation(id: string, patch: Partial<Conversation>): void {
    this.conversations.update((conversations) => conversations.map((conversation) => conversation.id === id ? { ...conversation, ...patch } : conversation));
  }

  private renameConversation(id: string, question: string): void {
    const title = question.length > 56 ? `${question.slice(0, 53)}...` : question;
    this.updateConversation(id, { title, updatedAt: new Date().toISOString() });
  }

  private markFeedback(messageId: string, feedback: Feedback): void {
    this.conversations.update((conversations) => conversations.map((conversation) => ({
      ...conversation,
      messages: conversation.messages.map((message) => message.id === messageId ? { ...message, feedback } : message),
    })));
    this.persistState();
  }

  private createConversation(): Conversation {
    const now = new Date().toISOString();
    return { id: this.makeId(), title: 'New chat', createdAt: now, updatedAt: now, messages: [] };
  }

  private toast(tone: Toast['tone'], message: string): void {
    const toast: Toast = { id: this.makeId(), tone, message };
    this.toasts.update((items) => [toast, ...items].slice(0, 4));
    window.setTimeout(() => this.toasts.update((items) => items.filter((item) => item.id !== toast.id)), 4500);
  }

  private describeError(error: unknown): string {
    if (error instanceof Error && error.message) return error.message;
    return 'Request failed. Check the backend logs for the exact cause.';
  }

  private persistState(): void {
    const payload = {
      apiBase: this.apiBase(),
      spaceFilter: this.spaceFilter(),
      activeConversationId: this.activeConversationId(),
      conversations: this.conversations().slice(0, 12),
    };
    localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
  }

  private restoreState(): void {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return;
    try {
      const saved = JSON.parse(raw) as Partial<{ apiBase: string; spaceFilter: string; activeConversationId: string; conversations: Conversation[] }>;
      if (saved.apiBase) this.apiBase.set(saved.apiBase);
      if (saved.spaceFilter) this.spaceFilter.set(saved.spaceFilter);
      if (Array.isArray(saved.conversations) && saved.conversations.length > 0) this.conversations.set(saved.conversations);
      if (saved.activeConversationId) this.activeConversationId.set(saved.activeConversationId);
    } catch {
      localStorage.removeItem(STORAGE_KEY);
    }
  }

  private makeId(): string {
    return globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(16).slice(2)}`;
  }
}

