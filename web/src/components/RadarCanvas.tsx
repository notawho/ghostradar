import React, { useEffect, useMemo, useRef } from "react";
import {
  MAP_CANVAS_SIZE,
  buildDust2BaseCanvas,
  canvasToNorm,
  normToCanvas,
} from "../canvas/mapRenderer";
import type {
  FrameState,
  MapGeometryResponse,
  ObserverSide,
  PredictResponse,
} from "../types";

interface RadarCanvasProps {
  mapGeometry: MapGeometryResponse | null;
  frame: FrameState | null;
  observerSide: ObserverSide;
  prediction: PredictResponse | null;
  revealPros: boolean;
  showGhostCloud: boolean;
  showFutures: boolean;
  dropSmokeMode: boolean;
  movedAgents: Record<number, [number, number]>;
  addedSmokes: [number, number][];
  onPause: () => void;
  onMoveAgent: (agentId: number, coords: [number, number]) => void;
  onEndDrag: () => void;
  onAddSmoke: (coords: [number, number]) => void;
  onRemoveSmoke: (smokeIdx: number) => void;
}

const SMOKE_RADIUS_NORM = 144.0 / (4.4 * 512.0); // 144 CS2 units in [-1, 1] space

export const RadarCanvas: React.FC<RadarCanvasProps> = ({
  mapGeometry,
  frame,
  observerSide,
  prediction,
  revealPros,
  showGhostCloud,
  showFutures,
  dropSmokeMode,
  movedAgents,
  addedSmokes,
  onPause,
  onMoveAgent,
  onEndDrag,
  onAddSmoke,
  onRemoveSmoke,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const heatCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const dragAgentRef = useRef<number | null>(null);

  const baseMapCanvas = useMemo(() => {
    if (!mapGeometry) return null;
    return buildDust2BaseCanvas(mapGeometry);
  }, [mapGeometry]);

  // Keep latest props in a ref so the 60fps requestAnimationFrame loop never restarts on state ticks
  const renderStateRef = useRef({
    baseMapCanvas,
    frame,
    observerSide,
    prediction,
    revealPros,
    showGhostCloud,
    showFutures,
    dropSmokeMode,
    movedAgents,
    addedSmokes,
  });

  renderStateRef.current = {
    baseMapCanvas,
    frame,
    observerSide,
    prediction,
    revealPros,
    showGhostCloud,
    showFutures,
    dropSmokeMode,
    movedAgents,
    addedSmokes,
  };

  useEffect(() => {
    if (!heatCanvasRef.current) {
      const hc = document.createElement("canvas");
      hc.width = 512;
      hc.height = 512;
      heatCanvasRef.current = hc;
    }

    let rafId = 0;

    const draw = (nowMs: number) => {
      const canvas = canvasRef.current;
      if (!canvas) {
        rafId = requestAnimationFrame(draw);
        return;
      }

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = canvas.getBoundingClientRect();
      const cssSize = Math.max(320, Math.round(Math.min(rect.width, rect.height || rect.width)));
      const targetPx = Math.round(cssSize * dpr);
      if (canvas.width !== targetPx || canvas.height !== targetPx) {
        canvas.width = targetPx;
        canvas.height = targetPx;
      }

      const ctx = canvas.getContext("2d");
      if (!ctx) {
        rafId = requestAnimationFrame(draw);
        return;
      }

      const state = renderStateRef.current;
      const size = cssSize;
      ctx.save();
      ctx.scale(dpr, dpr);

      // 1. Draw crisp Dust II contour map
      if (state.baseMapCanvas) {
        ctx.drawImage(state.baseMapCanvas, 0, 0, MAP_CANVAS_SIZE, MAP_CANVAS_SIZE, 0, 0, size, size);
      } else {
        ctx.fillStyle = "#05080f";
        ctx.fillRect(0, 0, size, size);
      }

      const curFrame = state.frame;
      if (!curFrame) {
        ctx.restore();
        rafId = requestAnimationFrame(draw);
        return;
      }

      const obsMask: boolean[] =
        state.observerSide === "CT"
          ? curFrame.obs_mask_ct
          : state.observerSide === "T"
            ? curFrame.obs_mask_t
            : new Array(10).fill(true);

      const pred = state.prediction;
      const pulsePhase = (nowMs % 3200) / 3200; // 0..1 animation phase across 8s trajectory

      // 2. Gaussian Ghost Cloud Heatmap for hidden living enemies
      if (state.showGhostCloud && pred && heatCanvasRef.current) {
        const hc = heatCanvasRef.current;
        const hctx = hc.getContext("2d");
        const hSize = hc.width;
        if (hctx) {
          hctx.clearRect(0, 0, hSize, hSize);
          hctx.save();
          hctx.globalCompositeOperation = "lighter";

          const kCount = pred.ghost_belief_t0.length;
          const sigmaPx = Math.max(12, hSize * 0.036);

          for (let a = 0; a < 10; a++) {
            const isHiddenLiving = pred.alive_t0[a] && !pred.obs_mask_t0[a];
            if (!isHiddenLiving) continue;

            const isT = a >= 5;
            const r = isT ? 245 : 56;
            const g = isT ? 130 : 189;
            const b = isT ? 25 : 248;

            for (let k = 0; k < kCount; k++) {
              const pt = pred.ghost_belief_t0[k][a];
              const [hx, hy] = normToCanvas(pt[0], pt[1], hSize);
              const grad = hctx.createRadialGradient(hx, hy, 0, hx, hy, sigmaPx);
              const alphaPeak = Math.min(0.28, 3.2 / Math.max(kCount, 1));
              grad.addColorStop(0, `rgba(${r}, ${g}, ${b}, ${alphaPeak.toFixed(3)})`);
              grad.addColorStop(0.45, `rgba(${r}, ${g}, ${b}, ${(alphaPeak * 0.45).toFixed(3)})`);
              grad.addColorStop(1, `rgba(${r}, ${g}, ${b}, 0)`);
              hctx.fillStyle = grad;
              hctx.beginPath();
              hctx.arc(hx, hy, sigmaPx, 0, Math.PI * 2);
              hctx.fill();
            }
          }
          hctx.restore();

          ctx.save();
          ctx.globalAlpha = 0.9;
          ctx.drawImage(hc, 0, 0, hSize, hSize, 0, 0, size, size);
          ctx.restore();
        }
      }

      // 3. Future Trajectory Ribbons + Animated Rollout Pulses
      if (state.showFutures && pred) {
        const kCount = pred.trajectories.length;
        const tLen = pred.mean_trajectories.length;
        const maxDrawK = Math.min(kCount, 24);
        const pulseFloat = pulsePhase * Math.max(1, tLen - 1);
        const pulseIdx = Math.min(tLen - 1, Math.floor(pulseFloat));
        const pulseFrac = pulseFloat - pulseIdx;

        for (let a = 0; a < 10; a++) {
          if (!pred.alive_t0[a]) continue;
          const isT = a >= 5;
          const isObs = pred.obs_mask_t0[a];
          const strokeRgb = isT ? "245, 158, 11" : "56, 189, 248";

          // Sampled fan paths
          ctx.save();
          ctx.lineWidth = 1.0;
          ctx.strokeStyle = `rgba(${strokeRgb}, ${isObs ? 0.14 : 0.1})`;
          for (let k = 0; k < maxDrawK; k++) {
            const traj = pred.trajectories[k];
            ctx.beginPath();
            for (let t = 0; t < tLen; t++) {
              const [px, py] = normToCanvas(traj[t][a][0], traj[t][a][1], size);
              if (t === 0) ctx.moveTo(px, py);
              else ctx.lineTo(px, py);
            }
            ctx.stroke();
          }

          // Mean trajectory path
          ctx.lineWidth = isObs ? 2.0 : 1.75;
          ctx.strokeStyle = `rgba(${strokeRgb}, ${isObs ? 0.72 : 0.58})`;
          if (!isObs) ctx.setLineDash([4, 4]);
          ctx.beginPath();
          for (let t = 0; t < tLen; t++) {
            const [px, py] = normToCanvas(
              pred.mean_trajectories[t][a][0],
              pred.mean_trajectories[t][a][1],
              size,
            );
            if (t === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
          ctx.stroke();
          ctx.setLineDash([]);

          // Animated pulse dot along mean future path
          const nextIdx = Math.min(tLen - 1, pulseIdx + 1);
          const mx =
            pred.mean_trajectories[pulseIdx][a][0] * (1 - pulseFrac) +
            pred.mean_trajectories[nextIdx][a][0] * pulseFrac;
          const my =
            pred.mean_trajectories[pulseIdx][a][1] * (1 - pulseFrac) +
            pred.mean_trajectories[nextIdx][a][1] * pulseFrac;
          const [dotX, dotY] = normToCanvas(mx, my, size);

          ctx.fillStyle = `rgba(${strokeRgb}, 0.95)`;
          ctx.beginPath();
          ctx.arc(dotX, dotY, 3.2, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        }
      }

      // 4. Reveal Real Pros Overlay (Ground-Truth Future + Error Vectors + Pro Markers)
      if (state.revealPros && pred) {
        ctx.save();
        for (let a = 0; a < 10; a++) {
          if (!pred.alive_t0[a] || pred.obs_mask_t0[a]) continue;

          // Ground truth future dashed trace
          if (pred.ground_truth_future.length > 1) {
            ctx.strokeStyle = "rgba(16, 185, 129, 0.5)";
            ctx.lineWidth = 1.5;
            ctx.setLineDash([3, 3]);
            ctx.beginPath();
            for (let t = 0; t < pred.ground_truth_future.length; t++) {
              const [gx, gy] = normToCanvas(
                pred.ground_truth_future[t][a][0],
                pred.ground_truth_future[t][a][1],
                size,
              );
              if (t === 0) ctx.moveTo(gx, gy);
              else ctx.lineTo(gx, gy);
            }
            ctx.stroke();
            ctx.setLineDash([]);
          }

          // Error line from ghost centroid to ground truth t=0
          const meanPt = pred.mean_trajectories[0][a];
          const gtPt = pred.ground_truth_t0[a];
          const [cx, cy] = normToCanvas(meanPt[0], meanPt[1], size);
          const [gx, gy] = normToCanvas(gtPt[0], gtPt[1], size);

          ctx.strokeStyle = "rgba(244, 63, 94, 0.85)";
          ctx.lineWidth = 1.6;
          ctx.setLineDash([4, 3]);
          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.lineTo(gx, gy);
          ctx.stroke();
          ctx.setLineDash([]);

          // Ghost centroid cross
          ctx.strokeStyle = "rgba(244, 63, 94, 0.9)";
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.moveTo(cx - 4, cy - 4);
          ctx.lineTo(cx + 4, cy + 4);
          ctx.moveTo(cx + 4, cy - 4);
          ctx.lineTo(cx - 4, cy + 4);
          ctx.stroke();

          // Error label in CS2 units
          const errUnits = pred.ghost_errors_units[String(a)];
          if (errUnits !== undefined) {
            const lx = (cx + gx) * 0.5;
            const ly = (cy + gy) * 0.5 - 8;
            ctx.font = "700 10px 'JetBrains Mono', ui-monospace, monospace";
            ctx.textAlign = "center";
            ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
            ctx.fillRect(lx - 24, ly - 8, 48, 14);
            ctx.fillStyle = "#fda4af";
            ctx.fillText(`${Math.round(errUnits)}u`, lx, ly + 2);
          }
        }
        ctx.restore();
      }

      // 5. Real Utility (Smokes / Molotovs) & Counterfactual Smokes
      const smokePx = SMOKE_RADIUS_NORM * (size * 0.5);
      for (const util of curFrame.utilities) {
        const [ux, uy] = normToCanvas(util.nx, util.ny, size);
        ctx.save();
        if (util.is_smoke) {
          const grad = ctx.createRadialGradient(ux, uy, 2, ux, uy, smokePx);
          grad.addColorStop(0, "rgba(203, 213, 225, 0.58)");
          grad.addColorStop(0.65, "rgba(148, 163, 184, 0.34)");
          grad.addColorStop(1, "rgba(148, 163, 184, 0)");
          ctx.fillStyle = grad;
          ctx.beginPath();
          ctx.arc(ux, uy, smokePx, 0, Math.PI * 2);
          ctx.fill();

          ctx.strokeStyle = "rgba(226, 232, 240, 0.45)";
          ctx.lineWidth = 1.1;
          ctx.beginPath();
          ctx.arc(ux, uy, smokePx * 0.72, 0, Math.PI * 2);
          ctx.stroke();
        } else {
          const grad = ctx.createRadialGradient(ux, uy, 2, ux, uy, smokePx * 0.85);
          grad.addColorStop(0, "rgba(249, 115, 22, 0.52)");
          grad.addColorStop(1, "rgba(239, 68, 68, 0)");
          ctx.fillStyle = grad;
          ctx.beginPath();
          ctx.arc(ux, uy, smokePx * 0.85, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      }

      // Counterfactual smokes
      state.addedSmokes.forEach(([snx, sny], idx) => {
        const [sx, sy] = normToCanvas(snx, sny, size);
        ctx.save();
        const grad = ctx.createRadialGradient(sx, sy, 2, sx, sy, smokePx);
        grad.addColorStop(0, "rgba(45, 212, 191, 0.52)");
        grad.addColorStop(0.7, "rgba(20, 184, 166, 0.25)");
        grad.addColorStop(1, "rgba(20, 184, 166, 0)");
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(sx, sy, smokePx, 0, Math.PI * 2);
        ctx.fill();

        ctx.strokeStyle = "#2dd4bf";
        ctx.lineWidth = 1.6;
        ctx.setLineDash([5, 3]);
        ctx.beginPath();
        ctx.arc(sx, sy, smokePx * 0.82, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.font = "700 9px 'JetBrains Mono', ui-monospace, monospace";
        ctx.textAlign = "center";
        ctx.fillStyle = "#5eead4";
        ctx.fillText(`CF SMK ${idx + 1}`, sx, sy - smokePx * 0.9);
        ctx.restore();
      });

      // 6. Planted Bomb Indicator
      if (curFrame.bomb_planted && curFrame.bomb_pos) {
        const [bx, by] = normToCanvas(curFrame.bomb_pos[0], curFrame.bomb_pos[1], size);
        const ringR = 8 + 10 * ((nowMs % 1000) / 1000);
        const ringAlpha = 1 - (nowMs % 1000) / 1000;
        ctx.save();
        ctx.strokeStyle = `rgba(239, 68, 68, ${ringAlpha.toFixed(2)})`;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(bx, by, ringR, 0, Math.PI * 2);
        ctx.stroke();

        ctx.fillStyle = "#ef4444";
        ctx.beginPath();
        ctx.moveTo(bx, by - 6);
        ctx.lineTo(bx + 6, by);
        ctx.lineTo(bx, by + 6);
        ctx.lineTo(bx - 6, by);
        ctx.closePath();
        ctx.fill();
        ctx.font = "700 9px 'JetBrains Mono', ui-monospace, monospace";
        ctx.textAlign = "center";
        ctx.fillStyle = "#fecaca";
        ctx.fillText("C4", bx, by - 10);
        ctx.restore();
      }

      // 7. Player Tokens (Observed, Revealed Pros, Dead, Counterfactual Drag)
      for (const agent of curFrame.agents) {
        const isCT = agent.team === "CT";
        const baseColor = isCT ? "#38bdf8" : "#f59e0b";
        const isObserved = obsMask[agent.agent_id];
        const movedCoord = state.movedAgents[agent.agent_id];
        const isMoved = movedCoord !== undefined;

        const drawNx = isMoved ? movedCoord[0] : agent.nx;
        const drawNy = isMoved ? movedCoord[1] : agent.ny;
        const [px, py] = normToCanvas(drawNx, drawNy, size);

        if (!agent.alive) {
          // Dead player X marker
          ctx.save();
          ctx.strokeStyle = isCT ? "rgba(56, 189, 248, 0.42)" : "rgba(245, 158, 11, 0.42)";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(px - 4.5, py - 4.5);
          ctx.lineTo(px + 4.5, py + 4.5);
          ctx.moveTo(px + 4.5, py - 4.5);
          ctx.lineTo(px - 4.5, py + 4.5);
          ctx.stroke();
          ctx.restore();
          continue;
        }

        const shouldDraw =
          state.observerSide === "GOD" || isObserved || state.revealPros || isMoved;
        if (!shouldDraw) continue;

        // Draw displacement arrow if player was dragged in counterfactual mode
        if (isMoved) {
          const [origX, origY] = normToCanvas(agent.nx, agent.ny, size);
          ctx.save();
          ctx.strokeStyle = "rgba(45, 212, 191, 0.8)";
          ctx.lineWidth = 1.6;
          ctx.setLineDash([4, 3]);
          ctx.beginPath();
          ctx.moveTo(origX, origY);
          ctx.lineTo(px, py);
          ctx.stroke();
          ctx.setLineDash([]);

          ctx.strokeStyle = "rgba(45, 212, 191, 0.5)";
          ctx.beginPath();
          ctx.arc(origX, origY, 6, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        }

        // FOV vision cone (canvas Y is inverted vs CS2 world Y, so screenYaw = -agent.yaw_rad)
        if (isObserved || state.observerSide === "GOD") {
          const screenYaw = -agent.yaw_rad;
          const halfFov = (65 * Math.PI) / 180;
          const coneLen = size * 0.065;
          ctx.save();
          const coneGrad = ctx.createRadialGradient(px, py, 4, px, py, coneLen);
          coneGrad.addColorStop(
            0,
            isCT ? "rgba(56, 189, 248, 0.24)" : "rgba(245, 158, 11, 0.24)",
          );
          coneGrad.addColorStop(1, "rgba(0, 0, 0, 0)");
          ctx.fillStyle = coneGrad;
          ctx.beginPath();
          ctx.moveTo(px, py);
          ctx.arc(px, py, coneLen, screenYaw - halfFov, screenYaw + halfFov);
          ctx.closePath();
          ctx.fill();
          ctx.restore();
        }

        // Muzzle flash ring if firing
        if (agent.is_firing && (isObserved || state.observerSide === "GOD")) {
          ctx.save();
          ctx.strokeStyle = "rgba(253, 224, 71, 0.85)";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(px, py, 13, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        }

        // Player circle
        const isRevealedGhost = !isObserved && state.observerSide !== "GOD" && !isMoved;
        const r = 8.5;
        ctx.save();

        if (isRevealedGhost) {
          // Ground-truth revealed pro emerald outer ring
          ctx.strokeStyle = "#10b981";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(px, py, r + 3.5, 0, Math.PI * 2);
          ctx.stroke();
        } else if (isMoved) {
          ctx.strokeStyle = "#2dd4bf";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(px, py, r + 3.5, 0, Math.PI * 2);
          ctx.stroke();
        }

        ctx.fillStyle = isRevealedGhost ? "#064e3b" : "#0b111e";
        ctx.beginPath();
        ctx.arc(px, py, r, 0, Math.PI * 2);
        ctx.fill();

        // HP arc around border
        const hpFrac = Math.max(0.05, Math.min(1, agent.hp / 100));
        ctx.strokeStyle = "rgba(15, 23, 42, 0.85)";
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        ctx.arc(px, py, r, 0, Math.PI * 2);
        ctx.stroke();

        ctx.strokeStyle = isRevealedGhost ? "#34d399" : baseColor;
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        ctx.arc(px, py, r, -Math.PI / 2, -Math.PI / 2 + hpFrac * Math.PI * 2);
        ctx.stroke();

        // Player index number
        ctx.font = "700 10px 'JetBrains Mono', ui-monospace, monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillStyle = isRevealedGhost ? "#a7f3d0" : "#f8fafc";
        ctx.fillText(String((agent.agent_id % 5) + 1), px, py + 0.5);

        if (agent.has_bomb && (isObserved || state.observerSide === "GOD" || isRevealedGhost)) {
          ctx.fillStyle = "#ef4444";
          ctx.beginPath();
          ctx.arc(px + 7, py - 7, 3.2, 0, Math.PI * 2);
          ctx.fill();
        }

        ctx.restore();
      }

      ctx.restore();
      rafId = requestAnimationFrame(draw);
    };

    rafId = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(rafId);
  }, []);

  const getPointerNorm = (e: React.PointerEvent<HTMLCanvasElement>): [number, number] | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const cx = e.clientX - rect.left;
    const cy = e.clientY - rect.top;
    return canvasToNorm(cx, cy, rect.width);
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    const norm = getPointerNorm(e);
    if (!canvas || !norm || !frame) return;

    const rect = canvas.getBoundingClientRect();
    const size = rect.width;
    const clickX = e.clientX - rect.left;
    const clickY = e.clientY - rect.top;

    if (dropSmokeMode) {
      onPause();
      // Remove existing CF smoke if clicked near it
      for (let i = 0; i < addedSmokes.length; i++) {
        const [sx, sy] = normToCanvas(addedSmokes[i][0], addedSmokes[i][1], size);
        if (Math.hypot(clickX - sx, clickY - sy) <= 22) {
          onRemoveSmoke(i);
          return;
        }
      }
      onAddSmoke(norm);
      return;
    }

    const obsMask =
      observerSide === "CT"
        ? frame.obs_mask_ct
        : observerSide === "T"
          ? frame.obs_mask_t
          : new Array(10).fill(true);

    let bestId: number | null = null;
    let bestDist = 22;
    for (const agent of frame.agents) {
      if (!agent.alive) continue;
      const isMoved = movedAgents[agent.agent_id] !== undefined;
      const visible = observerSide === "GOD" || obsMask[agent.agent_id] || revealPros || isMoved;
      if (!visible) continue;

      const coords = isMoved ? movedAgents[agent.agent_id] : [agent.nx, agent.ny];
      const [ax, ay] = normToCanvas(coords[0], coords[1], size);
      const dist = Math.hypot(clickX - ax, clickY - ay);
      if (dist < bestDist) {
        bestDist = dist;
        bestId = agent.agent_id;
      }
    }

    if (bestId !== null) {
      dragAgentRef.current = bestId;
      canvas.setPointerCapture(e.pointerId);
      onPause();
      onMoveAgent(bestId, norm);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (dragAgentRef.current === null) return;
    const norm = getPointerNorm(e);
    if (!norm) return;
    onMoveAgent(dragAgentRef.current, norm);
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (dragAgentRef.current !== null) {
      dragAgentRef.current = null;
      canvasRef.current?.releasePointerCapture(e.pointerId);
      onEndDrag();
    }
  };

  return (
    <div className="relative flex aspect-square w-full max-w-[740px] items-center justify-center rounded-xl border border-slate-800/90 bg-[#05080f] shadow-[0_0_50px_rgba(2,6,23,0.9)]">
      <canvas
        ref={canvasRef}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        className={`h-full w-full rounded-xl touch-none ${
          dropSmokeMode ? "cursor-crosshair" : "cursor-grab active:cursor-grabbing"
        }`}
      />
      {dropSmokeMode && (
        <div className="pointer-events-none absolute top-3 left-1/2 -translate-x-1/2 rounded-full border border-teal-400/50 bg-teal-950/85 px-3 py-1 font-mono text-[11px] font-semibold text-teal-200 shadow-lg backdrop-blur">
          DROP SMOKE MODE — Click map to place (or click CF smoke to remove)
        </div>
      )}
    </div>
  );
};
