const TYPE_COLORS = {
  loitering: "#f59e0b",
  crowd_surge: "#ef4444",
  speed_anomaly: "#8b5cf6",
  forbidden_zone: "#dc2626",
  trajectory_anomaly: "#3b82f6",
  disappearance: "#6b7280",
};

export default function AlertPanel({ alerts, onClear, compact = false }) {
  if (!alerts.length)
    return <div className="empty">No alerts{compact ? "" : " — system nominal ✓"}</div>;

  return (
    <div className={`alert-panel ${compact ? "compact" : ""}`}>
      {!compact && (
        <div className="alert-header">
          <span>{alerts.length} alert{alerts.length !== 1 ? "s" : ""}</span>
          {onClear && <button className="btn-sm" onClick={onClear}>Clear</button>}
        </div>
      )}
      <div className="alert-list">
        {[...alerts].reverse().map((a, i) => (
          <div
            key={i}
            className="alert-item"
            style={{ borderLeftColor: TYPE_COLORS[a.type] ?? "#999" }}
          >
            <div className="alert-type" style={{ color: TYPE_COLORS[a.type] ?? "#999" }}>
              {a.type.replace(/_/g, " ").toUpperCase()}
            </div>
            <div className="alert-msg">{a.message}</div>
            <div className="alert-meta">
              conf: {(a.confidence * 100).toFixed(0)}%
              {a.track_id != null && <> · track #{a.track_id}</>}
              · frame {a.frame_id}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
