import { useRef, useEffect } from "react";

// ──── HeatmapCanvas ────
export default function HeatmapCanvas({ tracks, width = 960, height = 540 }) {
  const canvasRef = useRef(null);
  const bufRef = useRef(new Float32Array(width * height));

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");

    // Decay existing heatmap
    const buf = bufRef.current;
    for (let i = 0; i < buf.length; i++) buf[i] *= 0.97;

    // Add current track centers
    for (const t of tracks) {
      if (!t.center) continue;
      const [cx, cy] = t.center;
      // Map to heatmap resolution (assumes 1920x1080 source)
      const hx = Math.round((cx / 1920) * width);
      const hy = Math.round((cy / 1080) * height);
      const r = 18;
      for (let dy = -r; dy <= r; dy++) {
        for (let dx = -r; dx <= r; dx++) {
          const px = hx + dx, py = hy + dy;
          if (px < 0 || px >= width || py < 0 || py >= height) continue;
          const dist = Math.hypot(dx, dy) / r;
          if (dist > 1) continue;
          buf[py * width + px] += (1 - dist) * 0.4;
        }
      }
    }

    // Find max for normalization
    let max = 1;
    for (let i = 0; i < buf.length; i++) if (buf[i] > max) max = buf[i];

    // Draw
    const imgData = ctx.createImageData(width, height);
    for (let i = 0; i < buf.length; i++) {
      const v = Math.min(1, buf[i] / max);
      const [r, g, b] = heatColor(v);
      imgData.data[i * 4 + 0] = r;
      imgData.data[i * 4 + 1] = g;
      imgData.data[i * 4 + 2] = b;
      imgData.data[i * 4 + 3] = v > 0.02 ? Math.round(v * 200) : 0;
    }
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#111";
    ctx.fillRect(0, 0, width, height);
    ctx.putImageData(imgData, 0, 0);
  }, [tracks, width, height]);

  return (
    <div className="canvas-wrap">
      <canvas ref={canvasRef} width={width} height={height} className="heatmap-canvas" />
      <div className="canvas-label">Presence Heatmap</div>
    </div>
  );
}

function heatColor(v) {
  // Cold → warm: blue → cyan → green → yellow → red
  const stops = [
    [0,   [0, 0, 180]],
    [0.25,[0, 200, 255]],
    [0.5, [0, 220, 0]],
    [0.75,[255, 220, 0]],
    [1.0, [255, 0, 0]],
  ];
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i];
    const [t1, c1] = stops[i + 1];
    if (v >= t0 && v <= t1) {
      const f = (v - t0) / (t1 - t0);
      return c0.map((c, j) => Math.round(c + f * (c1[j] - c)));
    }
  }
  return [255, 0, 0];
}
