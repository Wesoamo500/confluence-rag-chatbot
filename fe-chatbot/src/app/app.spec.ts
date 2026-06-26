import { TestBed } from '@angular/core/testing';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { App } from './app';

describe('App', () => {
  beforeEach(async () => {
    localStorage.clear();
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(
        JSON.stringify({
          status: 'ok',
          checks: {
            qdrant: 'ok',
            rag_pipeline: 'configured',
            ingestion_pipeline: 'configured',
          },
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      ),
    );

    await TestBed.configureTestingModule({
      imports: [App],
    }).compileComponents();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('should create the app', () => {
    const fixture = TestBed.createComponent(App);
    expect(fixture.componentInstance).toBeTruthy();
  });

  it('should render the assistant workspace', async () => {
    const fixture = TestBed.createComponent(App);
    fixture.detectChanges();
    await fixture.whenStable();
    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.textContent).toContain('Dodokpo Docs Assistant');
    expect(compiled.textContent).toContain('Source evidence');
  });
  it('should consume chat stream and append assistant response', async () => {
    const encoder = new TextEncoder();
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode('event: metadata\ndata: {"query_id":"q1","conversation_id":"c1","citations":[{"title":"Runbook","url":"https://example.test/runbook"}]}\n\n'));
        controller.enqueue(encoder.encode('event: token\ndata: "hello "\n\n'));
        controller.enqueue(encoder.encode('event: token\ndata: "world"\n\n'));
        controller.enqueue(encoder.encode('event: done\ndata: {"query_id":"q1","conversation_id":"c1"}\n\n'));
        controller.close();
      },
    });

    const fetchMock = vi.mocked(globalThis.fetch);
    fetchMock.mockResolvedValueOnce(
      new Response(JSON.stringify({ status: 'ok', checks: {} }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    );
    fetchMock.mockResolvedValueOnce(new Response(stream, { status: 200, headers: { 'Content-Type': 'text/event-stream' } }));

    const fixture = TestBed.createComponent(App);
    const app = fixture.componentInstance;
    app.draft.set('What changed?');

    await app.sendMessage();

    expect(fetchMock.mock.calls[1][0]).toBe('http://127.0.0.1:8000/api/chat/stream');
    const messages = app.activeMessages();
    expect(messages[messages.length - 1].role).toBe('assistant');
    expect(messages[messages.length - 1].content).toBe('hello world');
    expect(messages[messages.length - 1].queryId).toBe('q1');
    expect(messages[messages.length - 1].citations?.[0].title).toBe('Runbook');
  });
});

