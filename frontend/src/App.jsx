import { useState, useEffect, useRef, useCallback } from "react";
import TrackTable from "./components/TrackTable";
import AlertPanel from "./components/AlertPanel";
import HeatmapCanvas from "./components/HeatmapCanvas";
import StatsBar from "./components/StatsBar";
import VideoFeed from "./components/VideoFeed";
import TrajectoryMap from "./components/TrajectoryMap";
import { useWebSocket } from "./hooks/useWebSocket";
import { useAlerts } from "./hooks/useAlerts";

const WS_URL = import.meta.env.VITE_WS_URL || "ws://localhost:8000/ws";
const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

export default function App() {
  const [activeTab, setActiveTab] = useState("live");
  const { packet, connected, latency } = useWebSocket(WS_URL);
  const { alerts, clearAlerts } = useAlerts(packet);
  const [showZoneEditor, setShowZoneEditor] = useState(false);

  const tabs = [
    { id: "live",       label: "Live Feed" },
    { id: "tracks",     label: "Tracks" },
    { id: "heatmap",    label: "Heatmap" },
    { id: "trajectory", label: "Trajectories" },
    { id: "alerts",     label: `Alerts${alerts.length > 0 ? ` (${alerts.length})` : ""}` },
  ];

  return (
    <div className="app">
      <header className="header">
        <div className="header-left">
          <span className="logo">OmniTrack</span>
          <span className={`conn-badge ${connected ? "conn-ok" : "conn-err"}`}>
            {connected ? "● LIVE" : "○ DISCONNECTED"}
          </span>
        </div>
        <StatsBar packet={packet} latency={latency} apiUrl={API_URL} />
      </header>

      <nav className="tabs">
        {tabs.map((t) => (
          <button
            key={t.id}
            className={`tab-btn ${activeTab === t.id ? "active" : ""}`}
            onClick={() => setActiveTab(t.id)}
          >
            {t.label}
          </button>
        ))}
      </nav>

      <main className="main-content">
        {activeTab === "live" && (
          <div className="live-layout">
            <VideoFeed apiUrl={API_URL} packet={packet} />
            <div className="side-panel">
              <AlertPanel alerts={alerts.slice(-8)} compact />
            </div>
          </div>
        )}
        {activeTab === "tracks" && <TrackTable tracks={packet?.tracks ?? []} />}
        {activeTab === "heatmap" && (
          <HeatmapCanvas tracks={packet?.tracks ?? []} width={960} height={540} />
        )}
        {activeTab === "trajectory" && (
          <TrajectoryMap tracks={packet?.tracks ?? []} width={960} height={540} />
        )}
        {activeTab === "alerts" && (
          <AlertPanel alerts={alerts} onClear={clearAlerts} />
        )}
      </main>
    </div>
  );
}
