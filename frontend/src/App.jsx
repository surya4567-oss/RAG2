import React from "react";
import { NavLink, Route, Routes } from "react-router-dom";
import { Activity, MessageSquare, Sparkles } from "lucide-react";
import ChatPage from "./pages/ChatPage.jsx";
import ObservabilityPage from "./pages/ObservabilityPage.jsx";

export default function App() {
  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <Sparkles size={18} className="brand-icon" />
          <span>Hybrid RAG</span>
        </div>
        <nav className="nav-links">
          <NavLink to="/" end className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
            <MessageSquare size={15} />
            <span>Chat Interface</span>
          </NavLink>
          <NavLink to="/observability" className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
            <Activity size={15} />
            <span>Observability</span>
          </NavLink>
        </nav>
      </header>

      <main className="main-content">
        <Routes>
          <Route path="/" element={<ChatPage />} />
          <Route path="/observability" element={<ObservabilityPage />} />
        </Routes>
      </main>
    </div>
  );
}
