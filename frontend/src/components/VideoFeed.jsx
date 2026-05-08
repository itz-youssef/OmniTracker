// ──── VideoFeed.jsx ────
import { useEffect, useRef, useState } from "react";

export default function VideoFeed({ apiUrl, packet }) {
  const imgRef = useRef(null);
  const [useStream, setUseStream] = useState(true);

  // Refresh MJPEG URL to avoid caching
  const streamUrl = `${apiUrl}/stream/mjpeg`;

  return (
    <div className="video-feed">
      <div className="feed-header">
        <span>Live Feed</span>
        <button className="btn-sm" onClick={() => setUseStream((v) => !v)}>
          {useStream ? "Switch to Polling" : "Switch to Stream"}
        </button>
      </div>
      {useStream ? (
        <img
          ref={imgRef}
          src={streamUrl}
          alt="Live feed"
          className="feed-img"
          onError={() => setUseStream(false)}
        />
      ) : (
        <PollingFeed apiUrl={apiUrl} />
      )}
      <div className="feed-overlay">
        <span>Tracks: {packet?.tracks?.length ?? 0}</span>
        <span>Frame: {packet?.frame_id ?? 0}</span>
      </div>
    </div>
  );
}

function PollingFeed({ apiUrl }) {
  const [src, setSrc] = useState("");
  useEffect(() => {
    const id = setInterval(async () => {
      try {
        const r = await fetch(`${apiUrl}/frame/base64`);
        const d = await r.json();
        setSrc(`data:image/jpeg;base64,${d.image}`);
      } catch {}
    }, 100);
    return () => clearInterval(id);
  }, [apiUrl]);
  return <img src={src} alt="Polled feed" className="feed-img" />;
}
