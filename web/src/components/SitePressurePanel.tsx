import React from "react";
import type { SitePressure } from "../types";

interface SitePressurePanelProps {
  sitePressure: SitePressure | null;
  baselineSitePressure: SitePressure | null;
  isCounterfactual: boolean;
}

const ZONE_META: Array<{ key: keyof SitePressure; label: string }> = [
  { key: "a_site", label: "A-SITE" },
  { key: "mid", label: "MID" },
  { key: "b_site", label: "B-SITE" },
];

export const SitePressurePanel: React.FC<SitePressurePanelProps> = ({
  sitePressure,
  baselineSitePressure,
  isCounterfactual,
}) => {
  return (
    <div className="rounded-xl border border-slate-800 bg-[#0b111e] p-3.5">
      <div className="mb-3 flex items-center justify-between">
        <div>
          <h3 className="font-mono text-xs font-bold tracking-wider text-slate-200 uppercase">
            Site-Pressure Forecast (8s)
          </h3>
          <p className="text-[11px] text-slate-400">CT Control vs. T Pressure across Dust II</p>
        </div>
        <div className="flex items-center gap-2 font-mono text-[10px]">
          <span className="flex items-center gap-1 text-sky-400">
            <span className="inline-block h-2 w-2 rounded-full bg-sky-400" /> CT
          </span>
          <span className="flex items-center gap-1 text-amber-400">
            <span className="inline-block h-2 w-2 rounded-full bg-amber-400" /> T
          </span>
        </div>
      </div>

      {!sitePressure ? (
        <div className="py-5 text-center font-mono text-xs text-slate-500">
          Run simulation to compute site pressure...
        </div>
      ) : (
        <div className="space-y-3">
          {ZONE_META.map(({ key, label }) => {
            const cur = sitePressure[key];
            const base = baselineSitePressure ? baselineSitePressure[key] : cur;
            const deltaT = cur.t_pressure - base.t_pressure;
            const deltaAbs = Math.abs(deltaT);

            return (
              <div key={key} className="rounded-lg border border-slate-800/80 bg-[#11192a]/70 p-2.5">
                <div className="mb-1.5 flex items-center justify-between font-mono text-xs">
                  <span className="font-bold text-slate-200">{label}</span>
                  <div className="flex items-center gap-2">
                    <span className="text-sky-400">{cur.ct_control.toFixed(1)}% CT</span>
                    <span className="text-slate-600">|</span>
                    <span className="text-amber-400">{cur.t_pressure.toFixed(1)}% T</span>
                    {isCounterfactual && deltaAbs >= 0.05 && (
                      <span
                        className={`rounded px-1.5 py-0.5 text-[10px] font-bold ${
                          deltaT > 0
                            ? "bg-amber-500/20 text-amber-300"
                            : "bg-sky-500/20 text-sky-300"
                        }`}
                      >
                        {deltaT > 0 ? `+${deltaT.toFixed(1)}% T` : `${deltaT.toFixed(1)}% T`}
                      </span>
                    )}
                  </div>
                </div>

                {/* Primary (Counterfactual or Real) stacked bar */}
                <div className="flex h-2.5 w-full overflow-hidden rounded-full bg-slate-900">
                  <div
                    className="h-full bg-gradient-to-r from-sky-600 to-sky-400 transition-all duration-300"
                    style={{ width: `${cur.ct_control}%` }}
                  />
                  <div
                    className="h-full bg-gradient-to-r from-amber-500 to-orange-500 transition-all duration-300"
                    style={{ width: `${cur.t_pressure}%` }}
                  />
                </div>

                {/* Baseline comparison bar when in Counterfactual Mode */}
                {isCounterfactual && (
                  <div className="mt-1.5">
                    <div className="mb-0.5 flex justify-between font-mono text-[10px] text-slate-400">
                      <span>Real Baseline</span>
                      <span>
                        {base.ct_control.toFixed(1)}% CT / {base.t_pressure.toFixed(1)}% T
                      </span>
                    </div>
                    <div className="flex h-1.5 w-full overflow-hidden rounded-full bg-slate-900/90 opacity-75">
                      <div
                        className="h-full bg-sky-500/70"
                        style={{ width: `${base.ct_control}%` }}
                      />
                      <div
                        className="h-full bg-amber-500/70"
                        style={{ width: `${base.t_pressure}%` }}
                      />
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
