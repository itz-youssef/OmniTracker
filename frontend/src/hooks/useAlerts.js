import { useState, useEffect } from "react";

export function useAlerts(packet) {
  const [alerts, setAlerts] = useState([]);

  useEffect(() => {
    if (!packet?.alerts?.length) return;
    setAlerts((prev) => {
      const combined = [...prev, ...packet.alerts];
      // Deduplicate by timestamp + type
      const seen = new Set();
      const deduped = combined.filter((a) => {
        const key = `${a.type}_${a.track_id}_${Math.floor(a.timestamp)}`;
        if (seen.has(key)) return false;
        seen.add(key);
        return true;
      });
      return deduped.slice(-500); // Cap at 500
    });
  }, [packet]);

  const clearAlerts = () => setAlerts([]);

  return { alerts, clearAlerts };
}
