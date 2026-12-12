import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  BarChart3,
  Cloud,
  Eye,
  Flame,
  Loader2,
  Pause,
  Play,
  RotateCcw,
  Shield,
  SkipBack,
  SkipForward,
  Sparkles,
  Target,
} from "lucide-react";
import {
  fetchBenchmarks,
  fetchHealth,
  fetchMapGeometry,
  fetchRoundDetail,
  fetchRounds,
  postPredict,
} from "./api/client";
import { BenchmarkDrawer } from "./components/BenchmarkDrawer";
import { RadarCanvas } from "./components/RadarCanvas";
import { SitePressurePanel } from "./components/SitePressurePanel";
import type {
  BenchmarkResults,
  HealthResponse,
  MapGeometryResponse,
  ObserverSide,
  PredictResponse,
  RoundDetailResponse,
  RoundSummary,
} from "./types";

export const App: React.FC = () => {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [mapGeometry, setMapGeometry] = useState<MapGeometryResponse | null>(null);
  const [benchmarks, setBenchmarks] = useState<BenchmarkResults | null>(null);
  const [rounds, setRounds] = useState<RoundSummary[]>([]);
  const [selectedRoundId, setSelectedRoundId] = useState<string>("");
  const [roundDetail, setRoundDetail] = useState<RoundDetailResponse | null>(null);
  const [frameIdx, setFrameIdx] = useState<number>(0);

  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [observerSide, setObserverSide] = useState<ObserverSide>("CT");
  const [revealPros, setRevealPros] = useState<boolean>(false);
  const [showGhostCloud, setShowGhostCloud] = useState<boolean>(true);
  const [showFutures, setShowFutures] = useState<boolean>(true);
  const [benchmarkOpen, setBenchmarkOpen] = useState<boolean>(false);

  const [dropSmokeMode, setDropSmokeMode] = useState<boolean>(false);
  const [movedAgents, setMovedAgents] = useState<Record<number, [number, number]>>({});
  const [addedSmokes, setAddedSmokes] = useState<[number, number][]>([]);

  const [prediction, setPrediction] = useState<PredictResponse | null>(null);
  const [isPredicting, setIsPredicting] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const lastInferenceParamsRef = useRef<{ numSamples: number; numSteps: number }>({
    numSamples: 24,
    numSteps: 6,
  });

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  // Initial bootstrap: health, map geometry, benchmarks, rounds list
  useEffect(() => {
    let mounted = true;
    Promise.all([
      fetchHealth(),
      fetchMapGeometry(),
      fetchBenchmarks().catch(() => null),
      fetchRounds(),
    ])
      .then(([h, map, bench, rnds]) => {
        if (!mounted) return;
        setHealth(h);
        setMapGeometry(map);
        setBenchmarks(bench);
        setRounds(rnds);
        if (rnds.length > 0) {
          const preferred = rnds.find((r) => r.bomb_planted && r.has_smokes) ?? rnds[0];
          setSelectedRoundId(preferred.round_id);
        }
      })
      .catch((err: unknown) => {
        if (!mounted) return;
        setErrorMsg(err instanceof Error ? err.message : "Failed to connect to GhostRadar API");
      });

    return () => {
      mounted = false;
    };
  }, []);

  // Fetch round detail when selectedRoundId changes
  useEffect(() => {
    if (!selectedRoundId) return;
    let active = true;
    abortRef.current?.abort();
    setIsPlaying(false);
    setIsPredicting(false);
    setRoundDetail(null);
    setMovedAgents({});
    setAddedSmokes([]);
    setDropSmokeMode(false);
    setPrediction(null);
    setErrorMsg(null);

    fetchRoundDetail(selectedRoundId)
      .then((detail) => {
        if (!active) return;
        setRoundDetail(detail);
        setFrameIdx(detail.default_frame_idx);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setErrorMsg(err instanceof Error ? err.message : "Failed to load round");
      });

    return () => {
      active = false;
    };
  }, [selectedRoundId]);

  const hasCounterfactual =
    Object.keys(movedAgents).length > 0 || addedSmokes.length > 0;

  const runInference = useCallback(
    async (numSamples: number, numSteps: number) => {
      if (!selectedRoundId || !roundDetail || roundDetail.round_id !== selectedRoundId) return;
      lastInferenceParamsRef.current = { numSamples, numSteps };
      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      setIsPredicting(true);
      setErrorMsg(null);

      const timeoutId = window.setTimeout(() => ctrl.abort("timeout"), 45_000);
      try {
        const res = await postPredict(
          {
            round_id: selectedRoundId,
            frame_idx: frameIdx,
            observer_side: observerSide,
            num_samples: numSamples,
            num_steps: numSteps,
            seed: 42,
            counterfactual_overrides: hasCounterfactual
              ? {
                  moved_agents: movedAgents,
                  added_smokes: addedSmokes,
                }
              : null,
          },
          ctrl.signal,
        );
        if (abortRef.current === ctrl) {
          setPrediction(res);
        }
      } catch (err: unknown) {
        if (abortRef.current !== ctrl) return;
        if (ctrl.signal.reason === "timeout") {
          setErrorMsg("Prediction timed out after 45s");
        } else if (err instanceof DOMException && err.name === "AbortError") {
          return;
        } else {
          setErrorMsg(err instanceof Error ? err.message : "Prediction failed");
        }
      } finally {
        window.clearTimeout(timeoutId);
        if (abortRef.current === ctrl) {
          setIsPredicting(false);
        }
      }
    },
    [selectedRoundId, roundDetail, frameIdx, observerSide, hasCounterfactual, movedAgents, addedSmokes],
  );

  // Auto-run fast preview inference when paused on a new frame or observer side
  useEffect(() => {
    if (isPlaying || !roundDetail || roundDetail.round_id !== selectedRoundId) return;
    const timer = window.setTimeout(() => {
      void runInference(24, 6);
    }, 350);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedRoundId, frameIdx, observerSide, isPlaying, roundDetail]);

  // 4 Hz playback timer
  useEffect(() => {
    if (!isPlaying || !roundDetail) return;
    const id = window.setInterval(() => {
      setFrameIdx((prev) => {
        if (prev + 1 >= roundDetail.num_frames) {
          setIsPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, 250);
    return () => window.clearInterval(id);
  }, [isPlaying, roundDetail]);

  const currentFrame = useMemo(() => {
    if (!roundDetail) return null;
    return roundDetail.frames[Math.min(frameIdx, roundDetail.frames.length - 1)] ?? null;
  }, [roundDetail, frameIdx]);

  const currentSummary = useMemo(
    () => rounds.find((r) => r.round_id === selectedRoundId) ?? null,
    [rounds, selectedRoundId],
  );

  const handleMoveAgent = useCallback((agentId: number, coords: [number, number]) => {
    setMovedAgents((prev) => ({
      ...prev,
      [agentId]: [Number(coords[0].toFixed(4)), Number(coords[1].toFixed(4))],
    }));
  }, []);

  const handleAddSmoke = useCallback((coords: [number, number]) => {
    setAddedSmokes((prev) => {
      if (prev.length >= 3) {
        return [...prev.slice(1), [Number(coords[0].toFixed(4)), Number(coords[1].toFixed(4))]];
      }
      return [...prev, [Number(coords[0].toFixed(4)), Number(coords[1].toFixed(4))]];
    });
  }, []);

  const handleRemoveSmoke = useCallback((idx: number) => {
    setAddedSmokes((prev) => prev.filter((_, i) => i !== idx));
  }, []);

  const handleResetCounterfactuals = () => {
    setMovedAgents({});
    setAddedSmokes([]);
    setDropSmokeMode(false);
  };

  const hiddenAgentErrors = useMemo(() => {
    if (!prediction) return [];
    return Object.entries(prediction.ghost_errors_units).map(([aid, dist]) => ({
      agentId: Number(aid),
      centroidUnits: dist,
      minUnits: prediction.ghost_min_errors_units[aid] ?? dist,
    }));
  }, [prediction]);

  return (
    <div className="min-h-screen bg-[#05080f] text-slate-100">
      {/* Top Broadcast Header */}
      <header className="border-b border-slate-800/90 bg-[#080d18]/95 px-4 py-3 backdrop-blur">
        <div className="mx-auto flex max-w-[1520px] flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-sky-500/40 bg-sky-500/10 text-sky-400">
              <Target className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="font-mono text-sm font-bold tracking-wider text-slate-100 uppercase">
                  GhostRadar CS2
                </h1>
                <span className="rounded border border-sky-500/30 bg-sky-500/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-sky-300">
                  DE_DUST2 · FLOW DiT
                </span>
              </div>
              <p className="font-mono text-[11px] text-slate-400">
                Fog-of-War Multi-Agent Flow Matching &amp; Counterfactual Clutch Simulator
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            {/* Round Selector */}
            <div className="flex items-center gap-2 rounded-lg border border-slate-800 bg-[#0d1424] px-2.5 py-1.5">
              <span className="font-mono text-[10px] font-bold text-slate-400 uppercase">
                Round
              </span>
              <select
                value={selectedRoundId}
                onChange={(e) => setSelectedRoundId(e.target.value)}
                className="bg-transparent font-mono text-xs text-slate-100 focus:outline-none"
              >
                {rounds.map((r) => (
                  <option key={r.round_id} value={r.round_id} className="bg-[#0d1424]">
                    {r.round_id} ({r.duration_sec.toFixed(0)}s
                    {r.bomb_planted ? " · C4" : ""}
                    {r.has_smokes ? " · SMK" : ""})
                  </option>
                ))}
              </select>
            </div>

            {/* Device & Latency Pill */}
            <div className="flex items-center gap-2 rounded-lg border border-slate-800 bg-[#0d1424] px-3 py-1.5 font-mono text-[11px]">
              <Activity className="h-3.5 w-3.5 text-emerald-400" />
              <span className="text-slate-300">
                {health ? `${health.device.toUpperCase()} · ${health.dtype}` : "Connecting..."}
              </span>
              {prediction && (
                <>
                  <span className="text-slate-600">|</span>
                  <span className="text-sky-300">
                    K={prediction.num_samples} · {prediction.latency_ms.toFixed(0)} ms
                  </span>
                </>
              )}
            </div>

            {/* Benchmark Drawer Trigger */}
            <button
              type="button"
              onClick={() => setBenchmarkOpen(true)}
              className="flex items-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-500/10 px-3 py-1.5 font-mono text-xs font-semibold text-sky-300 transition hover:bg-sky-500/20"
            >
              <BarChart3 className="h-3.5 w-3.5" />
              Benchmarks
            </button>
          </div>
        </div>
      </header>

      {errorMsg && (
        <div className="mx-auto mt-3 max-w-[1520px] px-4">
          <div className="flex items-center justify-between gap-3 rounded-lg border border-rose-500/40 bg-rose-950/50 px-3 py-2 font-mono text-xs text-rose-200">
            <span>Error: {errorMsg}</span>
            <button
              type="button"
              onClick={() => {
                const { numSamples, numSteps } = lastInferenceParamsRef.current;
                void runInference(numSamples, numSteps);
              }}
              className="shrink-0 rounded border border-rose-400/50 bg-rose-900/60 px-2.5 py-1 text-[11px] font-semibold text-rose-100 transition hover:bg-rose-800/70"
            >
              Retry
            </button>
          </div>
        </div>
      )}

      {/* Main Tactical Broadcast Workspace */}
      <main className="mx-auto grid max-w-[1520px] grid-cols-1 gap-4 p-4 lg:grid-cols-12">
        {/* Left / Center Radar + Timeline */}
        <section className="flex flex-col items-center gap-3 lg:col-span-8">
          {/* Quick Layer Toggles Bar */}
          <div className="flex w-full max-w-[740px] flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-[#0b111e] px-3 py-2">
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => setRevealPros((v) => !v)}
                className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1 font-mono text-xs font-semibold transition ${
                  revealPros
                    ? "border-emerald-400/60 bg-emerald-500/20 text-emerald-300"
                    : "border-slate-700 bg-slate-900 text-slate-300 hover:border-slate-600"
                }`}
              >
                <Eye className="h-3.5 w-3.5" />
                Reveal Real Pros
              </button>

              <button
                type="button"
                onClick={() => setShowGhostCloud((v) => !v)}
                className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1 font-mono text-xs font-semibold transition ${
                  showGhostCloud
                    ? "border-amber-400/50 bg-amber-500/15 text-amber-300"
                    : "border-slate-700 bg-slate-900 text-slate-400"
                }`}
              >
                <Flame className="h-3.5 w-3.5" />
                Ghost Cloud
              </button>

              <button
                type="button"
                onClick={() => setShowFutures((v) => !v)}
                className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1 font-mono text-xs font-semibold transition ${
                  showFutures
                    ? "border-sky-400/50 bg-sky-500/15 text-sky-300"
                    : "border-slate-700 bg-slate-900 text-slate-400"
                }`}
              >
                <Sparkles className="h-3.5 w-3.5" />
                8s Futures
              </button>
            </div>

            <div className="flex items-center gap-2 font-mono text-[11px] text-slate-400">
              {isPredicting && (
                <span className="flex items-center gap-1 text-sky-400">
                  <Loader2 className="h-3.5 w-3.5 animate-spin" /> Sampling ODE...
                </span>
              )}
              {!isPredicting && currentFrame && (
                <span>
                  t = {currentFrame.t_elapsed_sec.toFixed(1)}s · Frame {frameIdx}/
                  {(roundDetail?.num_frames ?? 1) - 1}
                </span>
              )}
            </div>
          </div>

          {/* Interactive Canvas */}
          <RadarCanvas
            mapGeometry={mapGeometry}
            frame={currentFrame}
            observerSide={observerSide}
            prediction={prediction}
            revealPros={revealPros}
            showGhostCloud={showGhostCloud}
            showFutures={showFutures}
            dropSmokeMode={dropSmokeMode}
            movedAgents={movedAgents}
            addedSmokes={addedSmokes}
            onPause={() => setIsPlaying(false)}
            onMoveAgent={handleMoveAgent}
            onEndDrag={() => undefined}
            onAddSmoke={handleAddSmoke}
            onRemoveSmoke={handleRemoveSmoke}
          />

          {/* Timeline Scrubber & Playback Controls */}
          <div className="w-full max-w-[740px] rounded-xl border border-slate-800 bg-[#0b111e] p-3">
            <div className="flex items-center gap-3">
              <button
                type="button"
                onClick={() => {
                  setIsPlaying(false);
                  setFrameIdx((f) => Math.max(0, f - 4));
                }}
                className="rounded-lg border border-slate-700 bg-slate-900 p-1.5 text-slate-300 hover:text-white"
                title="Step back 1s"
              >
                <SkipBack className="h-4 w-4" />
              </button>

              <button
                type="button"
                onClick={() => setIsPlaying((p) => !p)}
                className="flex h-8 w-8 items-center justify-center rounded-lg bg-sky-500 text-slate-950 transition hover:bg-sky-400"
                title={isPlaying ? "Pause" : "Play (4 Hz)"}
              >
                {isPlaying ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
              </button>

              <button
                type="button"
                onClick={() => {
                  setIsPlaying(false);
                  setFrameIdx((f) =>
                    Math.min((roundDetail?.num_frames ?? 1) - 1, f + 4),
                  );
                }}
                className="rounded-lg border border-slate-700 bg-slate-900 p-1.5 text-slate-300 hover:text-white"
                title="Step forward 1s"
              >
                <SkipForward className="h-4 w-4" />
              </button>

              <div className="relative flex-1">
                <input
                  type="range"
                  min={0}
                  max={Math.max(0, (roundDetail?.num_frames ?? 1) - 1)}
                  value={frameIdx}
                  onChange={(e) => {
                    setIsPlaying(false);
                    setFrameIdx(Number(e.target.value));
                  }}
                  className="tactical-slider w-full"
                />
                {currentSummary?.plant_frame != null && roundDetail && (
                  <div
                    className="pointer-events-none absolute -top-2.5 h-2 w-2 -translate-x-1/2 rotate-45 bg-rose-500"
                    style={{
                      left: `${(currentSummary.plant_frame / Math.max(1, roundDetail.num_frames - 1)) * 100}%`,
                    }}
                    title="Bomb Plant"
                  />
                )}
              </div>

              <span className="w-20 text-right font-mono text-xs text-slate-300">
                {currentFrame ? `${currentFrame.t_elapsed_sec.toFixed(1)}s` : "0.0s"}
              </span>
            </div>
          </div>
        </section>

        {/* Right Broadcast Sidebar */}
        <aside className="flex flex-col gap-3 lg:col-span-4">
          {/* Observer Fog-of-War Mode Switcher */}
          <div className="rounded-xl border border-slate-800 bg-[#0b111e] p-3.5">
            <div className="mb-2 flex items-center justify-between">
              <h3 className="font-mono text-xs font-bold tracking-wider text-slate-200 uppercase">
                Observer Fog-of-War
              </h3>
              <Shield className="h-3.5 w-3.5 text-slate-400" />
            </div>
            <div className="grid grid-cols-3 gap-1.5">
              {(
                [
                  { id: "CT", label: "CT Fog", activeCls: "border-sky-400 bg-sky-500/20 text-sky-300" },
                  { id: "T", label: "T Fog", activeCls: "border-amber-400 bg-amber-500/20 text-amber-300" },
                  { id: "GOD", label: "God View", activeCls: "border-emerald-400 bg-emerald-500/20 text-emerald-300" },
                ] as const
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setObserverSide(opt.id)}
                  className={`rounded-lg border px-2 py-2 font-mono text-xs font-semibold transition ${
                    observerSide === opt.id
                      ? opt.activeCls
                      : "border-slate-800 bg-slate-900/70 text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          {/* Counterfactual "What-If" Clutch Controls */}
          <div className="rounded-xl border border-slate-800 bg-[#0b111e] p-3.5">
            <div className="mb-2 flex items-center justify-between">
              <div>
                <h3 className="font-mono text-xs font-bold tracking-wider text-teal-300 uppercase">
                  Counterfactual Simulator
                </h3>
                <p className="text-[11px] text-slate-400">
                  Drag any living player on the map or drop virtual smokes
                </p>
              </div>
              {hasCounterfactual && (
                <button
                  type="button"
                  onClick={handleResetCounterfactuals}
                  className="flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2 py-1 font-mono text-[10px] text-slate-300 hover:text-white"
                >
                  <RotateCcw className="h-3 w-3" /> Reset
                </button>
              )}
            </div>

            <div className="mb-3 grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => {
                  setIsPlaying(false);
                  setDropSmokeMode((m) => !m);
                }}
                className={`flex items-center justify-center gap-1.5 rounded-lg border px-3 py-2 font-mono text-xs font-semibold transition ${
                  dropSmokeMode
                    ? "border-teal-400 bg-teal-500/20 text-teal-200"
                    : "border-slate-700 bg-slate-900 text-slate-300 hover:border-slate-600"
                }`}
              >
                <Cloud className="h-3.5 w-3.5" />
                {dropSmokeMode ? "Smoke Tool: ON" : "Drop Smoke"}
              </button>

              <button
                type="button"
                disabled={isPredicting || !roundDetail}
                onClick={() => {
                  setIsPlaying(false);
                  setDropSmokeMode(false);
                  void runInference(50, 10);
                }}
                className="flex items-center justify-center gap-1.5 rounded-lg bg-gradient-to-r from-sky-500 to-teal-400 px-3 py-2 font-mono text-xs font-bold text-slate-950 shadow-lg transition hover:brightness-110 disabled:opacity-50"
              >
                {isPredicting ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Sparkles className="h-3.5 w-3.5" />
                )}
                Simulate 50 Futures
              </button>
            </div>

            <div className="flex flex-wrap gap-2 font-mono text-[11px] text-slate-400">
              <span className="rounded border border-slate-800 bg-slate-900/70 px-2 py-0.5">
                Moved Players: {Object.keys(movedAgents).length}
              </span>
              <span className="rounded border border-slate-800 bg-slate-900/70 px-2 py-0.5">
                Virtual Smokes: {addedSmokes.length}/3
              </span>
            </div>
          </div>

          {/* Real vs Counterfactual Site-Pressure Bars */}
          <SitePressurePanel
            sitePressure={prediction?.site_pressure ?? null}
            baselineSitePressure={prediction?.baseline_site_pressure ?? null}
            isCounterfactual={prediction?.is_counterfactual ?? false}
          />

          {/* Reveal Real Pros Error Readout */}
          {revealPros && hiddenAgentErrors.length > 0 && (
            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/20 p-3">
              <div className="mb-1.5 font-mono text-[11px] font-bold text-emerald-300 uppercase">
                Ghost Localization vs. Real Pros
              </div>
              <div className="grid grid-cols-2 gap-1.5 font-mono text-[11px]">
                {hiddenAgentErrors.map((e) => (
                  <div
                    key={e.agentId}
                    className="flex items-center justify-between rounded bg-slate-900/70 px-2 py-1"
                  >
                    <span className={e.agentId < 5 ? "text-sky-300" : "text-amber-300"}>
                      {e.agentId < 5 ? `CT-${e.agentId + 1}` : `T-${e.agentId - 4}`}
                    </span>
                    <span className="text-slate-200">
                      min {Math.round(e.minUnits)}u / mean {Math.round(e.centroidUnits)}u
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* 5v5 Roster Strip */}
          {currentFrame && (
            <div className="rounded-xl border border-slate-800 bg-[#0b111e] p-3.5">
              <h3 className="mb-2 font-mono text-xs font-bold tracking-wider text-slate-200 uppercase">
                Tactical Roster
              </h3>
              <div className="grid grid-cols-2 gap-2 font-mono text-[11px]">
                <div className="space-y-1">
                  {currentFrame.agents.slice(0, 5).map((a) => {
                    const isHidden =
                      a.alive && observerSide === "T" && !currentFrame.obs_mask_t[a.agent_id] && !revealPros;
                    return (
                      <div
                        key={a.agent_id}
                        className={`flex items-center justify-between rounded border px-2 py-1 ${
                          a.alive
                            ? "border-sky-500/25 bg-sky-950/20 text-slate-200"
                            : "border-slate-800/60 bg-slate-900/40 text-slate-600 line-through"
                        }`}
                      >
                        <span className="text-sky-400">CT-{a.agent_id + 1}</span>
                        <span>{!a.alive ? "DEAD" : isHidden ? "GHOST" : `${a.hp} HP`}</span>
                      </div>
                    );
                  })}
                </div>
                <div className="space-y-1">
                  {currentFrame.agents.slice(5, 10).map((a) => {
                    const isHidden =
                      a.alive && observerSide === "CT" && !currentFrame.obs_mask_ct[a.agent_id] && !revealPros;
                    return (
                      <div
                        key={a.agent_id}
                        className={`flex items-center justify-between rounded border px-2 py-1 ${
                          a.alive
                            ? "border-amber-500/25 bg-amber-950/20 text-slate-200"
                            : "border-slate-800/60 bg-slate-900/40 text-slate-600 line-through"
                        }`}
                      >
                        <span className="text-amber-400">T-{a.agent_id - 4}</span>
                        <span>{!a.alive ? "DEAD" : isHidden ? "GHOST" : `${a.hp} HP`}</span>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          )}
        </aside>
      </main>

      <BenchmarkDrawer
        open={benchmarkOpen}
        onClose={() => setBenchmarkOpen(false)}
        benchmarks={benchmarks}
      />
    </div>
  );
};

export default App;
