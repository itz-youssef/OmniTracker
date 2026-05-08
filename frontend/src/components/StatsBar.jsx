import { useRef, useEffect, useState } from "react";

// ──── TrajectoryMap ────
export function TrajectoryMap({ tracks, width = 960, height = 540 }) {
  const canvasRef = useRef(null);
  const historyRef = useRef({});

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");

    // Update histories
    for (const t of tracks) {
      if (!t.center) continue;
      if (!historyRef.current[t.track_id]) historyRef.current[t.track_id] = [];
      const h = historyRef.current[t.track_id];
      h.push([...t.center]);
      if (h.length > 150) h.shift();
    }

    // Prune old tracks
    const activeIds = new Set(tracks.map((t) => t.track_id));
    for (const id of Object.keys(historyRef.current)) {
      if (!activeIds.has(Number(id))) {
        if (historyRef.current[id].length > 0) {
          historyRef.current[id].shift();
          if (!historyRef.current[id].length) delete historyRef.current[id];
        }
      }
    }

    ctx.fillStyle = "rgba(10, 10, 20, 0.35)";
    ctx.fillRect(0, 0, width, height);

    const scaleX = width / 1920;
    const scaleY = height / 1080;

    for (const [id, history] of Object.entries(historyRef.current)) {
      if (history.length < 2) continue;
      const hue = (Number(id) * 67) % 360;
      for (let i = 1; i < history.length; i++) {
        const alpha = i / history.length;
        ctx.beginPath();
        ctx.moveTo(history[i - 1][0] * scaleX, history[i - 1][1] * scaleY);
        ctx.lineTo(history[i][0] * scaleX, history[i][1] * scaleY);
        ctx.strokeStyle = `hsla(${hue}, 80%, 60%, ${alpha})`;
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
      // Draw head
      const last = history[history.length - 1];
      ctx.beginPath();
      ctx.arc(last[0] * scaleX, last[1] * scaleY, 5, 0, Math.PI * 2);
      ctx.fillStyle = `hsl(${hue}, 80%, 70%)`;
      ctx.fill();
      ctx.fillStyle = "#fff";
      ctx.font = "10px monospace";
      ctx.fillText(`#${id}`, last[0] * scaleX + 7, last[1] * scaleY + 4);
    }
  }, [tracks, width, height]);

  return (
    <div className="canvas-wrap">
      <canvas ref={canvasRef} width={width} height={height} className="trajectory-canvas" />
      <div className="canvas-label">Track Trajectories</div>
    </div>
  );
}

export default TrajectoryMap;

// ──── StatsBar ────
export function StatsBar({ packet, latency, apiUrl }) {
  const [serverStats, setServerStats] = useState(null);

  useEffect(() => {
    const id = setInterval(async () => {
      try {
        const r = await fetch(`${apiUrl}/stats`);
        setServerStats(await r.json());
      } catch {}
    }, 2000);
    return () => clearInterval(id);
  }, [apiUrl]);

  const fps = serverStats?.fps ?? 0;
  const totalMs = packet?.latency?.total_ms ?? 0;
  const trackCount = packet?.tracks?.length ?? 0;

  return (
    <div className="stats-bar">
      <Stat label="FPS" value={fps.toFixed(1)} />
      <Stat label="Latency" value={`${totalMs}ms`} warn={totalMs > 33} />
      <Stat label="Tracks" value={trackCount} />
      <Stat label="Frame" value={packet?.frame_id ?? 0} />
      <Stat label="WS" value={`${latency}ms`} warn={latency > 200} />
    </div>
  );
}

function Stat({ label, value, warn = false }) {
  return (
    <div className="stat">
      <span className="stat-label">{label}</span>
      <span className={`stat-val ${warn ? "warn" : ""}`}>{value}</span>
    </div>
  );
}
