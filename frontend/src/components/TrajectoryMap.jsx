// ──── TrajectoryMap.jsx ────
// Lightweight 2D trajectory map. Keeps a short rolling history of each
// track's center point and draws fading polylines on a canvas. Pure
// React + Canvas2D — no external deps, no WebGL.
import { useEffect, useRef } from "react";

const HISTORY_LEN = 60;     // frames of trail per track
const TRAIL_FADE = 0.92;    // alpha multiplier per segment

function colorForId(id) {
  // Deterministic pleasant color from track id.
  const h = (id * 137) % 360;
  return `hsl(${h}, 70%, 60%)`;
}

export default function TrajectoryMap({ tracks = [], width = 960, height = 540 }) {
  const canvasRef = useRef(null);
  const historyRef = useRef(new Map());     // track_id -> [{x,y}, ...]
  const lastSeenRef = useRef(new Map());    // track_id -> frames since last seen

  useEffect(() => {
    const history = historyRef.current;
    const lastSeen = lastSeenRef.current;
    const seen = new Set();

    // Append current centers to history.
    for (const t of tracks) {
      if (!t || !t.bbox || t.bbox.length < 4) continue;
      const [x1, y1, x2, y2] = t.bbox;
      const cx = (x1 + x2) / 2;
      const cy = (y1 + y2) / 2;
      const id = t.track_id;
      seen.add(id);
      lastSeen.set(id, 0);

      let arr = history.get(id);
      if (!arr) {
        arr = [];
        history.set(id, arr);
      }
      arr.push({ x: cx, y: cy });
      if (arr.length > HISTORY_LEN) arr.shift();
    }

    // Age out tracks not seen for a while.
    for (const [id, age] of lastSeen.entries()) {
      if (!seen.has(id)) {
        lastSeen.set(id, age + 1);
        if (age + 1 > 90) {
          history.delete(id);
          lastSeen.delete(id);
        }
      }
    }

    // Render.
    const cv = canvasRef.current;
    if (!cv) return;
    const ctx = cv.getContext("2d");

    // Determine source frame size from any track's bbox extent or fall
    // back to the canvas size. We assume bbox coordinates are in pixel
    // space of the original video frame.
    let srcW = 1920, srcH = 1080;
    for (const t of tracks) {
      if (!t.bbox) continue;
      srcW = Math.max(srcW, t.bbox[2]);
      srcH = Math.max(srcH, t.bbox[3]);
    }
    const sx = width / srcW;
    const sy = height / srcH;

    ctx.fillStyle = "#0b0f17";
    ctx.fillRect(0, 0, width, height);

    // Light grid for context.
    ctx.strokeStyle = "rgba(255,255,255,0.05)";
    ctx.lineWidth = 1;
    const gx = 8, gy = 6;
    for (let i = 1; i < gx; i++) {
      const x = (width * i) / gx;
      ctx.beginPath();
      ctx.moveTo(x, 0); ctx.lineTo(x, height); ctx.stroke();
    }
    for (let j = 1; j < gy; j++) {
      const y = (height * j) / gy;
      ctx.beginPath();
      ctx.moveTo(0, y); ctx.lineTo(width, y); ctx.stroke();
    }

    // Draw trails.
    for (const [id, pts] of history.entries()) {
      if (pts.length < 2) continue;
      const col = colorForId(id);

      // Fading segments — newest is brightest.
      let alpha = 1.0;
      for (let i = pts.length - 1; i > 0; i--) {
        ctx.strokeStyle = col;
        ctx.globalAlpha = alpha;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(pts[i - 1].x * sx, pts[i - 1].y * sy);
        ctx.lineTo(pts[i].x * sx, pts[i].y * sy);
        ctx.stroke();
        alpha *= TRAIL_FADE;
      }
      ctx.globalAlpha = 1.0;

      // Head dot + label on the most recent point.
      const head = pts[pts.length - 1];
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.arc(head.x * sx, head.y * sy, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#fff";
      ctx.font = "12px ui-sans-serif, system-ui, sans-serif";
      ctx.fillText(`#${id}`, head.x * sx + 6, head.y * sy - 6);
    }
  }, [tracks, width, height]);

  return (
    <div className="trajectory-map">
      <div className="feed-header">
        <span>Trajectories ({tracks.length} active)</span>
      </div>
      <canvas
        ref={canvasRef}
        width={width}
        height={height}
        style={{ width: "100%", height: "auto", display: "block" }}
      />
    </div>
  );
}
