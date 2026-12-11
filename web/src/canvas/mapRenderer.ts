import type { MapGeometryResponse } from "../types";

export const MAP_CANVAS_SIZE = 1024;

export function normToCanvas(nx: number, ny: number, size: number): [number, number] {
  return [(nx + 1.0) * 0.5 * size, (ny + 1.0) * 0.5 * size];
}

export function canvasToNorm(cx: number, cy: number, size: number): [number, number] {
  const nx = Math.max(-1.0, Math.min(1.0, (cx / size) * 2.0 - 1.0));
  const ny = Math.max(-1.0, Math.min(1.0, (cy / size) * 2.0 - 1.0));
  return [nx, ny];
}

const LAYER_PALETTE: Record<number, [number, number, number, number]> = {
  0: [5, 8, 15, 255], // #05080f deep tactical void
  1: [16, 24, 39, 255], // #101827 outer structural wall bevel
  2: [56, 118, 175, 255], // #3876af crisp architectural contour edge
  3: [23, 35, 55, 255], // #172337 outer walkable corridor
  4: [30, 45, 70, 255], // #1e2d46 walkable floor core
};

export function buildDust2BaseCanvas(geometry: MapGeometryResponse): HTMLCanvasElement {
  const size = MAP_CANVAS_SIZE;
  const out = document.createElement("canvas");
  out.width = size;
  out.height = size;
  const ctx = out.getContext("2d");
  if (!ctx) return out;

  // 1. Base void fill
  ctx.fillStyle = "#05080f";
  ctx.fillRect(0, 0, size, size);

  // 2. Decode 256x256 uint8 walkable contour layers onto an offscreen canvas
  const mSize = geometry.mask_size;
  const binStr = atob(geometry.walkable_layers_b64);
  const maskCanvas = document.createElement("canvas");
  maskCanvas.width = mSize;
  maskCanvas.height = mSize;
  const mCtx = maskCanvas.getContext("2d");

  if (mCtx && binStr.length >= mSize * mSize) {
    const img = mCtx.createImageData(mSize, mSize);
    const data = img.data;
    for (let i = 0; i < mSize * mSize; i++) {
      const cls = binStr.charCodeAt(i);
      const [r, g, b, a] = LAYER_PALETTE[cls] ?? LAYER_PALETTE[0];
      const off = i * 4;
      data[off] = r;
      data[off + 1] = g;
      data[off + 2] = b;
      data[off + 3] = a;
    }
    mCtx.putImageData(img, 0, 0);

    // Upscale with smooth bilinear filtering for clean contours
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(maskCanvas, 0, 0, size, size);
    ctx.restore();

    // Subtle crisp edge glow pass using composite contour highlights
    ctx.save();
    ctx.globalAlpha = 0.28;
    ctx.filter = "blur(2.5px)";
    const edgeCanvas = document.createElement("canvas");
    edgeCanvas.width = mSize;
    edgeCanvas.height = mSize;
    const eCtx = edgeCanvas.getContext("2d");
    if (eCtx) {
      const eImg = eCtx.createImageData(mSize, mSize);
      for (let i = 0; i < mSize * mSize; i++) {
        const cls = binStr.charCodeAt(i);
        if (cls === 2) {
          const off = i * 4;
          eImg.data[off] = 56;
          eImg.data[off + 1] = 189;
          eImg.data[off + 2] = 248;
          eImg.data[off + 3] = 220;
        }
      }
      eCtx.putImageData(eImg, 0, 0);
      ctx.drawImage(edgeCanvas, 0, 0, size, size);
    }
    ctx.restore();
  }

  // 3. Tactical coordinate grid (subtle broadcast overlay)
  ctx.save();
  const gridSteps = 16;
  const stepPx = size / gridSteps;
  for (let i = 1; i < gridSteps; i++) {
    const pos = i * stepPx;
    ctx.strokeStyle = i % 4 === 0 ? "rgba(56, 189, 248, 0.085)" : "rgba(148, 163, 184, 0.035)";
    ctx.lineWidth = i % 4 === 0 ? 1 : 0.75;
    ctx.beginPath();
    ctx.moveTo(pos, 0);
    ctx.lineTo(pos, size);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(0, pos);
    ctx.lineTo(size, pos);
    ctx.stroke();
  }
  ctx.restore();

  // 4. Site zones (A-SITE, MID, B-SITE) & callout markers
  for (const zone of geometry.zones) {
    const [zx, zy] = normToCanvas(zone.center_nx, zone.center_ny, size);
    const radiusPx = zone.radius_norm * (size * 0.5);

    if (zone.is_site) {
      ctx.save();
      const grad = ctx.createRadialGradient(zx, zy, 4, zx, zy, radiusPx);
      const isAmber = zone.accent === "#f59e0b";
      grad.addColorStop(0, isAmber ? "rgba(245, 158, 11, 0.14)" : "rgba(56, 189, 248, 0.11)");
      grad.addColorStop(1, "rgba(0, 0, 0, 0)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(zx, zy, radiusPx, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = isAmber ? "rgba(245, 158, 11, 0.32)" : "rgba(56, 189, 248, 0.28)";
      ctx.lineWidth = 1.25;
      ctx.setLineDash([6, 5]);
      ctx.beginPath();
      ctx.arc(zx, zy, radiusPx * 0.62, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);

      // Site badge label
      ctx.font = "700 16px 'JetBrains Mono', ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillStyle = isAmber ? "rgba(251, 191, 36, 0.85)" : "rgba(125, 211, 252, 0.85)";
      ctx.fillText(zone.label, zx, zy);
      ctx.restore();
    } else {
      ctx.save();
      ctx.font = "600 12px 'JetBrains Mono', ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillStyle = "rgba(148, 163, 184, 0.56)";
      ctx.fillText(zone.label, zx, zy);
      ctx.restore();
    }
  }

  // 5. Outer radar border ticks & map watermark
  ctx.save();
  ctx.strokeStyle = "rgba(56, 189, 248, 0.22)";
  ctx.lineWidth = 2;
  ctx.strokeRect(1, 1, size - 2, size - 2);
  ctx.font = "600 12px 'JetBrains Mono', ui-monospace, monospace";
  ctx.fillStyle = "rgba(148, 163, 184, 0.5)";
  ctx.fillText("DE_DUST2 // TACTICAL RADAR", 18, size - 18);
  ctx.restore();

  return out;
}
