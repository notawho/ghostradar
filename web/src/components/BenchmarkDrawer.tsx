import React from "react";
import { BarChart3, Cpu, Layers, X } from "lucide-react";
import type { BenchmarkResults } from "../types";

interface BenchmarkDrawerProps {
  open: boolean;
  onClose: () => void;
  benchmarks: BenchmarkResults | null;
}

interface MetricRow {
  label: string;
  flowVal: number;
  lstmVal: number;
  unit: string;
  lowerIsBetter: boolean;
  decimals?: number;
}

export const BenchmarkDrawer: React.FC<BenchmarkDrawerProps> = ({
  open,
  onClose,
  benchmarks,
}) => {
  if (!open) return null;

  const rows: MetricRow[] = benchmarks
    ? [
        {
          label: "Ghost minDist@20 (Fog-of-War)",
          flowVal: benchmarks.flow_dit.metrics.ghost_min_dist_20_units,
          lstmVal: benchmarks.lstm_baseline.metrics.ghost_min_dist_20_units,
          unit: "u",
          lowerIsBetter: true,
        },
        {
          label: "minADE@20 (8s Trajectory)",
          flowVal: benchmarks.flow_dit.metrics.min_ade_20_units,
          lstmVal: benchmarks.lstm_baseline.metrics.min_ade_20_units,
          unit: "u",
          lowerIsBetter: true,
        },
        {
          label: "minFDE@20 (8s Endpoint)",
          flowVal: benchmarks.flow_dit.metrics.min_fde_20_units,
          lstmVal: benchmarks.lstm_baseline.metrics.min_fde_20_units,
          unit: "u",
          lowerIsBetter: true,
        },
        {
          label: "Walkable Wall-Violation %",
          flowVal: benchmarks.flow_dit.metrics.wall_violation_pct,
          lstmVal: benchmarks.lstm_baseline.metrics.wall_violation_pct,
          unit: "%",
          lowerIsBetter: true,
          decimals: 2,
        },
        {
          label: "Ghost minDist@1 (Single Sample)",
          flowVal: benchmarks.flow_dit.metrics.ghost_min_dist_1_units,
          lstmVal: benchmarks.lstm_baseline.metrics.ghost_min_dist_1_units,
          unit: "u",
          lowerIsBetter: true,
        },
      ]
    : [];

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/70 backdrop-blur-sm">
      <div className="flex h-full w-full max-w-xl flex-col overflow-y-auto border-l border-slate-800 bg-[#080d18] p-6 shadow-2xl">
        <div className="mb-5 flex items-start justify-between border-b border-slate-800 pb-4">
          <div>
            <div className="flex items-center gap-2 font-mono text-xs font-bold tracking-wider text-sky-400 uppercase">
              <BarChart3 className="h-4 w-4" /> Held-Out Test Ablation Benchmark
            </div>
            <h2 className="mt-1 text-lg font-bold text-slate-100">
              Flow Matching DiT vs. Deterministic LSTM
            </h2>
            {benchmarks && (
              <p className="mt-0.5 font-mono text-xs text-slate-400">
                {benchmarks.dataset} · {benchmarks.device} · {benchmarks.elapsed_minutes.toFixed(1)} min
              </p>
            )}
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-slate-700 bg-slate-900 p-1.5 text-slate-400 hover:text-slate-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {!benchmarks ? (
          <div className="py-12 text-center font-mono text-xs text-slate-400">
            Loading benchmark_results.json...
          </div>
        ) : (
          <div className="space-y-5">
            {/* Summary cards */}
            <div className="grid grid-cols-2 gap-3">
              <div className="rounded-xl border border-sky-500/30 bg-sky-950/20 p-3">
                <div className="flex items-center gap-1.5 font-mono text-[11px] font-bold text-sky-400">
                  <Cpu className="h-3.5 w-3.5" /> FLOW MATCHING DiT
                </div>
                <div className="mt-1 font-mono text-lg font-bold text-slate-100">
                  {(benchmarks.flow_dit.parameters / 1e6).toFixed(2)}M params
                </div>
                <div className="mt-0.5 font-mono text-[11px] text-slate-400">
                  Best epoch {benchmarks.flow_dit.best_epoch}/{benchmarks.flow_dit.epochs_completed} ·
                  val_loss {benchmarks.flow_dit.best_val_loss.toFixed(4)}
                </div>
                <div className="mt-1 font-mono text-[11px] text-sky-300">
                  K=50 T4 latency: {benchmarks.flow_dit.metrics.latency_k50_ms.toFixed(1)} ms
                </div>
              </div>

              <div className="rounded-xl border border-slate-700 bg-slate-900/60 p-3">
                <div className="flex items-center gap-1.5 font-mono text-[11px] font-bold text-slate-400">
                  <Layers className="h-3.5 w-3.5" /> LSTM BASELINE
                </div>
                <div className="mt-1 font-mono text-lg font-bold text-slate-200">
                  {(benchmarks.lstm_baseline.parameters / 1e6).toFixed(2)}M params
                </div>
                <div className="mt-0.5 font-mono text-[11px] text-slate-400">
                  Best epoch {benchmarks.lstm_baseline.best_epoch}/
                  {benchmarks.lstm_baseline.epochs_completed} · val_loss{" "}
                  {benchmarks.lstm_baseline.best_val_loss.toFixed(4)}
                </div>
                <div className="mt-1 font-mono text-[11px] text-slate-400">
                  Latency: {benchmarks.lstm_baseline.metrics.latency_k50_ms.toFixed(2)} ms
                </div>
              </div>
            </div>

            {/* Dataset Splits */}
            <div className="rounded-xl border border-slate-800 bg-[#0d1424] p-3 font-mono text-xs text-slate-300">
              <div className="mb-1 text-[11px] font-bold text-slate-400 uppercase">
                Dataset Splits &amp; Test Evaluation Scope
              </div>
              <div className="grid grid-cols-3 gap-2 text-[11px]">
                <div>
                  Train: <span className="text-slate-100">{benchmarks.splits.train_rounds}</span> rds (
                  {benchmarks.splits.train_windows.toLocaleString()} win)
                </div>
                <div>
                  Val: <span className="text-slate-100">{benchmarks.splits.val_rounds}</span> rds (
                  {benchmarks.splits.val_windows.toLocaleString()} win)
                </div>
                <div>
                  Test: <span className="text-sky-300">{benchmarks.splits.test_rounds}</span> rds (
                  {benchmarks.splits.test_windows.toLocaleString()} win)
                </div>
              </div>
              <div className="mt-1.5 text-[11px] text-slate-400">
                Evaluated {benchmarks.flow_dit.metrics.evaluated_scenes} scenes ·{" "}
                {benchmarks.flow_dit.metrics.evaluated_ghost_agents} hidden ghost agents ·{" "}
                {benchmarks.flow_dit.ode_solver}
              </div>
            </div>

            {/* Metric Comparison Bars */}
            <div className="space-y-3 rounded-xl border border-slate-800 bg-[#0d1424] p-4">
              {rows.map((row) => {
                const maxVal = Math.max(row.flowVal, row.lstmVal, 1e-6);
                const flowPct = (row.flowVal / maxVal) * 100;
                const lstmPct = (row.lstmVal / maxVal) * 100;
                const flowBetter = row.lowerIsBetter
                  ? row.flowVal < row.lstmVal
                  : row.flowVal > row.lstmVal;
                const dec = row.decimals ?? 1;
                const diffPct = ((row.lstmVal - row.flowVal) / Math.max(row.lstmVal, 1e-6)) * 100;

                return (
                  <div key={row.label} className="space-y-1">
                    <div className="flex items-center justify-between font-mono text-xs">
                      <span className="text-slate-200">{row.label}</span>
                      {flowBetter && (
                        <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] font-bold text-emerald-300">
                          {diffPct.toFixed(1)}% better
                        </span>
                      )}
                    </div>
                    <div className="space-y-1">
                      <div className="flex items-center gap-2 font-mono text-[11px]">
                        <span className="w-16 text-sky-400">FlowDiT</span>
                        <div className="h-2 flex-1 overflow-hidden rounded-full bg-slate-900">
                          <div
                            className="h-full rounded-full bg-sky-400"
                            style={{ width: `${flowPct}%` }}
                          />
                        </div>
                        <span className="w-16 text-right font-bold text-slate-100">
                          {row.flowVal.toFixed(dec)}
                          {row.unit}
                        </span>
                      </div>
                      <div className="flex items-center gap-2 font-mono text-[11px]">
                        <span className="w-16 text-slate-400">LSTM</span>
                        <div className="h-2 flex-1 overflow-hidden rounded-full bg-slate-900">
                          <div
                            className="h-full rounded-full bg-slate-500"
                            style={{ width: `${lstmPct}%` }}
                          />
                        </div>
                        <span className="w-16 text-right text-slate-300">
                          {row.lstmVal.toFixed(dec)}
                          {row.unit}
                        </span>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>

            {benchmarks.ablation_chart_url && (
              <div className="overflow-hidden rounded-xl border border-slate-800 bg-[#0d1424] p-2">
                <div className="mb-1.5 px-1 font-mono text-[11px] font-bold text-slate-400 uppercase">
                  Kaggle T4 Ablation Chart
                </div>
                <img
                  src={benchmarks.ablation_chart_url}
                  alt="FlowDiT vs LSTM Ablation Chart"
                  className="w-full rounded-lg border border-slate-800"
                />
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
