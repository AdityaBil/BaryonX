"use client";

import { useMemo, useState } from "react";
import type { StarProfileResponse } from "@/lib/types";

interface RadialHeatmapProps {
  profile: StarProfileResponse;
}

function colorForFraction(t: number): string {
  // Deep crust navy -> electric cyan -> violet -> bright amber/white core
  const c = Math.max(0, Math.min(1, t));
  if (c < 0.35) {
    const u = c / 0.35;
    const r = Math.round(12 + u * 22);
    const g = Math.round(24 + u * 187);
    const b = Math.round(58 + u * 180);
    return `rgb(${r},${g},${b})`;
  }
  if (c < 0.72) {
    const u = (c - 0.35) / 0.37;
    const r = Math.round(34 + u * 95);
    const g = Math.round(211 - u * 71);
    const b = Math.round(238 + u * 10);
    return `rgb(${r},${g},${b})`;
  }
  const u = (c - 0.72) / 0.28;
  const r = Math.round(129 + u * 124);
  const g = Math.round(140 + u * 85);
  const b = Math.round(248 - u * 120);
  return `rgb(${r},${g},${b})`;
}

export function RadialHeatmap({ profile }: RadialHeatmapProps) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const rings = useMemo(() => {
    const src = profile.rk45;
    const n = src.r_tilde.length;
    const count = 28;
    const epsMax = Math.max(...src.eps_mev, 1e-6);
    const epsMin = Math.max(Math.min(...src.eps_mev.filter((v) => v > 0)), 1e-6);
    const logMin = Math.log10(epsMin);
    const logMax = Math.log10(epsMax);

    const out = [];
    for (let k = count - 1; k >= 0; k--) {
      const idx = Math.min(n - 1, Math.round((k / (count - 1)) * (n - 1)));
      const rt = src.r_tilde[idx];
      const eps = Math.max(src.eps_mev[idx], epsMin);
      const frac = logMax > logMin ? (Math.log10(eps) - logMin) / (logMax - logMin) : 0;
      out.push({
        idx,
        rSvg: Math.max(4, rt * 92),
        rKm: src.r_km[idx],
        epsMeV: src.eps_mev[idx],
        pMeV: src.pressure_mev[idx],
        mMsun: src.mass_msun[idx],
        color: colorForFraction(frac),
      });
    }
    return out;
  }, [profile]);

  const active =
    hoverIdx !== null ? rings.find((r) => r.idx === hoverIdx) ?? rings[rings.length - 1] : rings[rings.length - 1];

  return (
    <div className="lab-panel flex h-full flex-col justify-between rounded-2xl p-5">
      <div>
        <div className="flex items-center justify-between">
          <div>
            <div className="font-mono text-[10px] uppercase tracking-[0.18em] text-cyanpulse">
              Backend RK45 Radial Cross-Section
            </div>
            <h3 className="mt-1 font-display text-base font-semibold text-white">
              Internal Energy-Density Profile ε(r)
            </h3>
          </div>
          <span className="rounded-md border border-emeraldtruth/35 bg-emeraldtruth/10 px-2 py-0.5 font-mono text-[10px] text-emeraldtruth">
            Live ODE Data
          </span>
        </div>

        <div className="mt-4 flex flex-col items-center gap-4 sm:flex-row sm:items-center sm:justify-around">
          <svg viewBox="-105 -105 210 210" className="h-52 w-52 shrink-0">
            {rings.map((ring) => (
              <circle
                key={ring.idx}
                cx={0}
                cy={0}
                r={ring.rSvg}
                fill={ring.color}
                stroke={hoverIdx === ring.idx ? "#ffffff" : "rgba(4,6,13,0.18)"}
                strokeWidth={hoverIdx === ring.idx ? 1.5 : 0.4}
                className="cursor-crosshair transition-opacity"
                onMouseEnter={() => setHoverIdx(ring.idx)}
                onMouseLeave={() => setHoverIdx(null)}
              />
            ))}
            <line x1={0} y1={0} x2={92} y2={0} stroke="rgba(255,255,255,0.45)" strokeDasharray="3 3" strokeWidth={0.8} />
            <text x={42} y={-5} fill="#e2e8f0" fontSize={7} fontFamily="monospace">
              R = {profile.rk45.radius_km.toFixed(2)} km
            </text>
          </svg>

          <div className="w-full max-w-[210px] space-y-2.5 font-mono text-xs">
            <div className="text-[10px] uppercase tracking-wider text-slate-500">
              {hoverIdx !== null ? "Inspected Shell" : "Core (r = 0)"}
            </div>
            <div className="flex justify-between border-b border-slate-800/80 pb-1.5">
              <span className="text-slate-400">Radius r</span>
              <span className="text-slate-100">{active.rKm.toFixed(2)} km</span>
            </div>
            <div className="flex justify-between border-b border-slate-800/80 pb-1.5">
              <span className="text-slate-400">ε(r)</span>
              <span className="text-plasma">{active.epsMeV.toFixed(2)} MeV/fm³</span>
            </div>
            <div className="flex justify-between border-b border-slate-800/80 pb-1.5">
              <span className="text-slate-400">P(r)</span>
              <span className="text-cyanbright">{active.pMeV.toExponential(2)} MeV/fm³</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">m(r)</span>
              <span className="text-emeraldtruth">{active.mMsun.toFixed(3)} M☉</span>
            </div>
          </div>
        </div>
      </div>

      {/* Log color legend */}
      <div className="mt-4">
        <div
          className="h-2 w-full rounded-full"
          style={{
            background:
              "linear-gradient(90deg, rgb(12,24,58) 0%, rgb(34,211,238) 35%, rgb(129,140,248) 72%, rgb(253,225,128) 100%)",
          }}
        />
        <div className="mt-1 flex justify-between font-mono text-[10px] text-slate-400">
          <span>Crust (log₁₀ ε)</span>
          <span>Hover shell to inspect</span>
          <span>Core ({profile.eps_c_mev.toFixed(0)} MeV/fm³)</span>
        </div>
      </div>
    </div>
  );
}
