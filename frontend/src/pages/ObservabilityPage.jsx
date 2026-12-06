import React, { useCallback, useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { AlertTriangle, Cpu, Database, GitBranch, RefreshCw, Server } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

export default function ObservabilityPage() {
  const [searchParams] = useSearchParams();
  const [summary, setSummary] = useState(null);
  const [selectedTraceId, setSelectedTraceId] = useState(searchParams.get("trace") || "");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadSummary = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const resp = await fetch("/api/observability/summary?limit=50");
      const raw = await resp.text();
      let data = null;
      try {
        data = raw ? JSON.parse(raw) : null;
      } catch {
        throw new Error(`Backend error (HTTP ${resp.status}). Ensure FastAPI is running on port 8000.`);
      }
      if (!resp.ok) throw new Error(data?.detail || `Failed to load observability summary (HTTP ${resp.status})`);
      setSummary(data);
      setSelectedTraceId((prev) => prev || data.traces?.[0]?.trace_id || "");
    } catch (err) {
      setError(err.message || "Error fetching observability metrics");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadSummary();
  }, [loadSummary]);

  const activeTrace = useMemo(() => {
    const traces = summary?.traces || [];
    return traces.find((t) => t.trace_id === selectedTraceId) || traces[0] || null;
  }, [summary, selectedTraceId]);

  const maxStageMs = useMemo(() => {
    const stages = activeTrace?.stages || [];
    return Math.max(1, ...stages.map((s) => Number(s.duration_ms || 0)));
  }, [activeTrace]);

  const ov = summary?.overview || {};
  const localCpu = summary?.live_resources?.local?.cpu_ram || {};
  const localGpu = summary?.live_resources?.local?.gpu || {};
  const remoteKaggle = summary?.live_resources?.remote_kaggle || activeTrace?.resources?.remote_kaggle;

  return (
    <div>
      <div className="obs-header">
        <div>
          <h2 style={{ margin: 0, fontSize: 18 }}>Pipeline & LLM Observability</h2>
          <div style={{ fontSize: 12.5, color: "var(--muted)" }}>
            Langfuse + OpenTelemetry Tracing, Token Usage, psutil / pynvml Resources & Error Monitoring
          </div>
        </div>
        <button className="primary-btn" type="button" onClick={loadSummary} disabled={loading}>
          <RefreshCw size={14} />
          <span>{loading ? "Refreshing..." : "Refresh"}</span>
        </button>
      </div>

      {error && (
        <div className="panel" style={{ borderColor: "var(--red)", marginBottom: 14, color: "#fca5a5" }}>
          {error}
        </div>
      )}

      {/* KPI Cards */}
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Total Traces</div>
          <div className="kpi-value">{ov.total_traces ?? 0}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Avg Query Latency</div>
          <div className="kpi-value">{ov.avg_duration_ms ? `${Math.round(ov.avg_duration_ms)} ms` : "—"}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Avg Tokens / Query</div>
          <div className="kpi-value">{ov.avg_tokens_per_query ?? 0}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Avg Tokens / Sec</div>
          <div className="kpi-value">{ov.avg_tokens_per_sec ?? "—"}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Error Rate</div>
          <div className="kpi-value" style={{ color: (ov.error_rate_percent || 0) > 0 ? "var(--amber)" : "var(--green)" }}>
            {ov.error_rate_percent ?? 0}%
          </div>
        </div>
      </div>

      {/* 1. Pipeline Tracing Waterfall + Trace Selector */}
      <div className="grid-2">
        <div className="panel">
          <h3 className="panel-title">
            <GitBranch size={15} /> Recent Traces ({(summary?.traces || []).length})
          </h3>
          <div className="table-wrap" style={{ maxHeight: 280, overflowY: "auto" }}>
            <table>
              <thead>
                <tr>
                  <th>Trace ID</th>
                  <th>Status</th>
                  <th>Duration</th>
                  <th>Tokens</th>
                </tr>
              </thead>
              <tbody>
                {(summary?.traces || []).map((t) => (
                  <tr
                    key={t.trace_id}
                    className={`trace-row ${activeTrace?.trace_id === t.trace_id ? "selected" : ""}`}
                    onClick={() => setSelectedTraceId(t.trace_id)}
                  >
                    <td className="mono">{t.trace_id.slice(0, 12)}...</td>
                    <td>
                      <span className={`badge ${t.status === "ok" && !(t.errors || []).length ? "green" : "amber"}`}>
                        {(t.errors || []).length ? `${t.errors.length} err` : t.status}
                      </span>
                    </td>
                    <td>{Math.round(t.duration_ms || 0)} ms</td>
                    <td>{t.token_usage?.query_usage?.total_tokens ?? 0}</td>
                  </tr>
                ))}
                {!(summary?.traces || []).length && (
                  <tr>
                    <td colSpan={4} style={{ color: "var(--muted)" }}>No traces recorded yet. Run a query in Chat Interface.</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>

        <div className="panel">
          <h3 className="panel-title">
            <GitBranch size={15} /> Stage Waterfall {activeTrace ? `(${activeTrace.trace_id.slice(0, 12)}...)` : ""}
          </h3>
          {(activeTrace?.stages || []).map((s) => (
            <div key={s.span_id} className="waterfall-row">
              <div className="mono">{s.stage_name}</div>
              <div className="bar-track">
                <div
                  className={`bar-fill ${s.status === "error" ? "error" : ""}`}
                  style={{ width: `${Math.max(2, (Number(s.duration_ms || 0) / maxStageMs) * 100)}%` }}
                />
              </div>
              <div className="mono">{Math.round(s.duration_ms || 0)} ms</div>
              <div>
                <span className={`badge ${s.status === "ok" ? "green" : "red"}`}>{s.status}</span>
              </div>
            </div>
          ))}
          {!(activeTrace?.stages || []).length && (
            <div style={{ color: "var(--muted)", fontSize: 13 }}>Select a trace to inspect its 9 pipeline stages.</div>
          )}
        </div>
      </div>

      {/* 2. Token Monitoring & 3. Resource Monitoring */}
      <div className="grid-2">
        <div className="panel">
          <h3 className="panel-title">
            <Database size={15} /> Token Consumption Over Time (Actual vs Estimated)
          </h3>
          <div style={{ width: "100%", height: 240 }}>
            <ResponsiveContainer>
              <BarChart data={summary?.token_timeseries || []}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="trace_id" tickFormatter={(v) => (v ? v.slice(0, 6) : "")} stroke="#64748b" fontSize={11} />
                <YAxis stroke="#64748b" fontSize={11} />
                <Tooltip contentStyle={{ background: "#ffffff", border: "1px solid #e2e8f0", color: "#0f172a", fontSize: 12 }} />
                <Legend />
                <Bar dataKey="prompt_tokens" stackId="a" fill="#3b82f6" name="Prompt" />
                <Bar dataKey="context_tokens" stackId="a" fill="#10b981" name="Context" />
                <Bar dataKey="completion_tokens" stackId="a" fill="#f59e0b" name="Completion" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel">
          <h3 className="panel-title">
            <Cpu size={15} /> Resource Monitoring (psutil & pynvml)
          </h3>
          <div className="res-kv">
            <div className="res-item"><strong>CPU</strong><div>{localCpu.cpu_percent ?? "—"}%</div></div>
            <div className="res-item"><strong>RAM</strong><div>{localCpu.ram_percent ?? "—"}% ({localCpu.ram_used_mb ?? "—"} MB)</div></div>
            <div className="res-item"><strong>Process RSS</strong><div>{localCpu.process_rss_mb ?? "—"} MB</div></div>
            <div className="res-item"><strong>Disk Free</strong><div>{localCpu.disk_free_gb ?? "—"} GB</div></div>
            <div className="res-item">
              <strong>Local GPU</strong>
              <div>{localGpu.gpu_available ? `${localGpu.gpu_name} (${localGpu.gpu_util_percent}%)` : "CPU-only / NVML unavailable"}</div>
            </div>
            <div className="res-item">
              <strong>Remote Kaggle GPU</strong>
              <div>
                {remoteKaggle?.resources?.gpu?.gpu_available
                  ? `${remoteKaggle.resources.gpu.gpu_name} (${remoteKaggle.resources.gpu.vram_used_mb}/${remoteKaggle.resources.gpu.vram_total_mb} MB)`
                  : "Not reported (set KAGGLE_METRICS_URL or X-Kaggle-Metrics)"}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* 4. LLM Monitoring */}
      <div className="panel" style={{ marginBottom: 16 }}>
        <h3 className="panel-title">
          <Server size={15} /> LLM Monitoring (Kaggle / Remote Inference)
        </h3>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Trace</th>
                <th>Role</th>
                <th>Model</th>
                <th>HTTP</th>
                <th>Client Latency</th>
                <th>Server Gen</th>
                <th>Tokens/s</th>
                <th>Finish</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {(summary?.llm_calls || []).slice(0, 15).map((c, idx) => (
                <tr key={idx}>
                  <td className="mono">{(c.trace_id || "").slice(0, 8)}</td>
                  <td>{c.role}</td>
                  <td className="mono">{c.model_name}</td>
                  <td>{c.http_status_code ?? "—"}</td>
                  <td>{Math.round(c.client_latency_ms || 0)} ms</td>
                  <td>{c.server_generation_latency_ms != null ? `${c.server_generation_latency_ms} ms` : "—"}</td>
                  <td>{c.tokens_per_second ?? "—"}</td>
                  <td>{c.finish_reason ?? "—"}</td>
                  <td><span className={`badge ${c.status === "ok" ? "green" : "red"}`}>{c.status}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* 5. Error Monitoring */}
      <div className="panel">
        <h3 className="panel-title">
          <AlertTriangle size={15} /> Error Monitoring ({(summary?.recent_errors || []).length})
        </h3>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Timestamp</th>
                <th>Trace</th>
                <th>Stage</th>
                <th>Category</th>
                <th>HTTP</th>
                <th>Type</th>
                <th>Message</th>
              </tr>
            </thead>
            <tbody>
              {(summary?.recent_errors || []).slice(0, 20).map((e, idx) => (
                <tr key={idx}>
                  <td className="mono">{(e.timestamp || "").slice(11, 19)}</td>
                  <td className="mono">{(e.trace_id || "").slice(0, 8)}</td>
                  <td className="mono">{e.stage}</td>
                  <td><span className="badge red">{e.category}</span></td>
                  <td>{e.http_status ?? "—"}</td>
                  <td className="mono">{e.exception_type}</td>
                  <td>{e.message}</td>
                </tr>
              ))}
              {!(summary?.recent_errors || []).length && (
                <tr>
                  <td colSpan={7} style={{ color: "var(--muted)" }}>No errors recorded.</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
