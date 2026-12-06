import React, { useState } from "react";
import { Loader2, Send } from "lucide-react";

export default function ChatPage() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);

  async function sendQuery(e) {
    e.preventDefault();
    const q = input.trim();
    if (!q || loading) return;
    setInput("");
    setMessages((prev) => [...prev, { role: "user", text: q }]);
    setLoading(true);
    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: q }),
      });
      const raw = await resp.text();
      let data = null;
      try {
        data = raw ? JSON.parse(raw) : null;
      } catch {
        throw new Error(
          resp.ok
            ? "Invalid JSON response from backend."
            : `Backend error (HTTP ${resp.status}). Ensure FastAPI is running on port 8000.`
        );
      }
      if (!resp.ok) {
        throw new Error(data?.detail || `Request failed (HTTP ${resp.status})`);
      }
      setMessages((prev) => [
        ...prev,
        { role: "assistant", text: data.answer || "No answer returned." },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: "assistant", text: err.message || "Unable to get a response." },
      ]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="chat-layout">
      <div className="chat-messages">
        {messages.length === 0 && (
          <div className="panel" style={{ color: "var(--muted)", fontSize: 14 }}>
            Ask a question to get started.
          </div>
        )}

        {messages.map((m, idx) => (
          <div key={idx} className={`msg-card ${m.role}`}>
            <div className="msg-answer">{m.text}</div>
          </div>
        ))}

        {loading && (
          <div className="msg-card assistant" style={{ display: "flex", alignItems: "center", gap: 8, color: "var(--muted)" }}>
            <Loader2 size={16} />
            <span>Thinking...</span>
          </div>
        )}
      </div>

      <form className="chat-input-form" onSubmit={sendQuery}>
        <input
          className="chat-input"
          placeholder="Ask a question..."
          value={input}
          onChange={(e) => setInput(e.target.value)}
          disabled={loading}
        />
        <button className="primary-btn" type="submit" disabled={loading || !input.trim()}>
          <Send size={14} />
          <span>Send</span>
        </button>
      </form>
    </div>
  );
}
