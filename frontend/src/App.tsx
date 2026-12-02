import { FormEvent, KeyboardEvent, useEffect, useRef, useState } from "react";

type Role = "user" | "assistant";
type ToolCall = { name: string; args: Record<string, unknown>; ok: boolean };
type TraceStep = Record<string, unknown> & { step: string; failed?: boolean };
type ChatResponse = {
  answer: string;
  sources: string[];
  tool_calls: ToolCall[];
  fallback: boolean;
  handoff: boolean;
  trace_id: string;
};
type ChatMessage = {
  id: string;
  role: Role;
  content: string;
  details?: ChatResponse;
};

const apiBase = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/$/, "");

function TracePanel({ traceId }: { traceId: string }) {
  const [open, setOpen] = useState(false);
  const [steps, setSteps] = useState<TraceStep[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!open || steps || loading || error) return;
    setLoading(true);
    fetch(`${apiBase}/traces/${encodeURIComponent(traceId)}`)
      .then(async (response) => {
        if (!response.ok) throw new Error(`Trace request failed (${response.status})`);
        return (await response.json()) as { steps: TraceStep[] };
      })
      .then((data) => setSteps(data.steps))
      .catch((reason: unknown) => {
        setError(reason instanceof Error ? reason.message : "Could not load trace.");
      })
      .finally(() => setLoading(false));
  }, [open, steps, loading, error, traceId]);

  return (
    <section className="trace-panel">
      <button
        className="trace-toggle"
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((value) => !value)}
      >
        <span>Trace</span>
        <span className="trace-id">{traceId.slice(0, 8)}</span>
        <span className="chevron" aria-hidden="true">{open ? "−" : "+"}</span>
      </button>
      {open && (
        <div className="trace-content">
          {loading && <p className="muted">Loading trace…</p>}
          {error && <p className="inline-error">{error}</p>}
          {steps?.map((step, index) => (
            <article className={`trace-step${step.failed ? " trace-failed" : ""}`} key={`${step.step}-${index}`}>
              <div className="trace-step-heading">
                <span>{step.step.replaceAll("_", " ")}</span>
                {step.failed && <span className="failure-tag">failed</span>}
              </div>
              <pre>{JSON.stringify(step, null, 2)}</pre>
            </article>
          ))}
        </div>
      )}
    </section>
  );
}

function AssistantDetails({ response }: { response: ChatResponse }) {
  return (
    <div className="assistant-details">
      {response.sources.length > 0 && (
        <div className="detail-row" aria-label="Sources">
          <span className="detail-label">Sources</span>
          <div className="chips">
            {response.sources.map((source) => <span className="source-chip" key={source}>{source}</span>)}
          </div>
        </div>
      )}
      {response.tool_calls.length > 0 && (
        <div className="detail-row" aria-label="Tool calls">
          <span className="detail-label">Tools</span>
          <div className="chips">
            {response.tool_calls.map((tool, index) => (
              <span className={`tool-badge ${tool.ok ? "tool-ok" : "tool-failed"}`} key={`${tool.name}-${index}`}>
                <span className="status-dot" />{tool.name} · {tool.ok ? "ok" : "failed"}
              </span>
            ))}
          </div>
        </div>
      )}
      {(response.fallback || response.handoff) && (
        <div className="status-notices">
          {response.fallback && <span className="fallback-badge">Fallback</span>}
          {response.handoff && <p className="handoff-notice">A human agent can help with this request.</p>}
        </div>
      )}
      <TracePanel traceId={response.trace_id} />
    </div>
  );
}

export default function App() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [draft, setDraft] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const bottomRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  async function sendMessage(event?: FormEvent) {
    event?.preventDefault();
    const content = draft.trim();
    if (!content || loading) return;

    const userMessage: ChatMessage = { id: crypto.randomUUID(), role: "user", content };
    const previousMessages = messages;
    setMessages((current) => [...current, userMessage]);
    setDraft("");
    setError("");
    setLoading(true);

    try {
      const response = await fetch(`${apiBase}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: content,
          history: previousMessages.map(({ role, content: text }) => ({ role, content: text })),
        }),
      });
      if (!response.ok) {
        const body = (await response.json().catch(() => ({}))) as { detail?: string };
        throw new Error(body.detail || `Request failed (${response.status})`);
      }
      const data = (await response.json()) as ChatResponse;
      setMessages((current) => [
        ...current,
        { id: data.trace_id, role: "assistant", content: data.answer, details: data },
      ]);
    } catch (reason: unknown) {
      setError(reason instanceof Error ? reason.message : "The assistant could not be reached.");
    } finally {
      setLoading(false);
      inputRef.current?.focus();
    }
  }

  function onComposerKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void sendMessage();
    }
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="#top" aria-label="Northstar support home">
          <span className="brand-mark">N</span>
          <span>northstar<span className="brand-light"> / support</span></span>
        </a>
        <div className="service-status"><span className="online-dot" />Local support assistant</div>
      </header>

      <section className="chat-layout" id="top">
        <aside className="intro-panel">
          <p className="eyebrow">CUSTOMER CARE</p>
          <h1>How can we<br />help today?</h1>
          <p className="intro-copy">Ask about orders, returns, delivery, or payments. Answers are grounded in the store’s support information.</p>
          <div className="suggestions-label">TRY ASKING</div>
          <div className="suggestion-list">
            <button type="button" onClick={() => setDraft("How many days to return an item?")}>What is the return window?</button>
            <button type="button" onClick={() => setDraft("Where is order ORD-1002?")}>Check an order status</button>
            <button type="button" onClick={() => setDraft("What payment methods do you accept?")}>Which payments are accepted?</button>
          </div>
          <div className="privacy-note"><span aria-hidden="true">◈</span> Chat is processed by Gemini and Cloudflare.</div>
        </aside>

        <section className="chat-card" aria-label="Support chat">
          <div className="chat-card-header">
            <div className="assistant-avatar" aria-hidden="true">N</div>
            <div><h2>Support assistant</h2><p><span className="online-dot" />Here to help</p></div>
            <span className="local-tag">LOCAL</span>
          </div>

          <div className="message-list" aria-live="polite">
            {messages.length === 0 && (
              <div className="welcome-message">
                <span className="message-time">JUST NOW</span>
                <p>Hi there. I can help with store policies and order questions. What would you like to know?</p>
              </div>
            )}
            {messages.map((message) => (
              <article className={`message message-${message.role}`} key={message.id}>
                {message.role === "assistant" && <div className="message-avatar" aria-hidden="true">N</div>}
                <div className="message-body">
                  <div className="message-meta">{message.role === "assistant" ? "SUPPORT ASSISTANT" : "YOU"}</div>
                  <p className="message-text">{message.content}</p>
                  {message.details && <AssistantDetails response={message.details} />}
                </div>
              </article>
            ))}
            {loading && (
              <div className="message message-assistant" role="status" aria-label="Assistant is responding">
                <div className="message-avatar" aria-hidden="true">N</div>
                <div className="typing-indicator"><span /><span /><span /><em>Thinking</em></div>
              </div>
            )}
            <div ref={bottomRef} />
          </div>

          {error && <div className="error-banner" role="alert"><strong>Message not sent.</strong> {error}</div>}

          <form className="composer" onSubmit={sendMessage}>
            <label className="sr-only" htmlFor="message-input">Your message</label>
            <textarea
              id="message-input"
              ref={inputRef}
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={onComposerKeyDown}
              placeholder="Write a message…"
              rows={1}
              maxLength={2000}
              disabled={loading}
            />
            <button className="send-button" type="submit" disabled={!draft.trim() || loading} aria-label="Send message">
              <span aria-hidden="true">↑</span>
            </button>
            <div className="composer-hint">Enter to send <span>·</span> Shift + Enter for a new line</div>
          </form>
          <p className="disclaimer">AI responses can be incomplete. Check cited policies for details.</p>
        </section>
      </section>
      <footer className="page-footer"><span>Northstar demo store</span><span>Support, made clearer.</span></footer>
    </main>
  );
}
