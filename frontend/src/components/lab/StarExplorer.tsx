"use client";

import dynamic from "next/dynamic";
import { useMemo } from "react";
import type { StarProfileResponse } from "@/lib/types";
import { PlotlyChart } from "@/components/PlotlyChart";
import { AnimatedNumber } from "@/components/AnimatedNumber";
import { RadialHeatmap } from "@/components/lab/RadialHeatmap";

const NeutronStar3D = dynamic(
  () => import("@/components/NeutronStar3D").then((m) => m.NeutronStar3D),
  {
    ssr: false,
    loading: () => (
      <div className="flex h-[360px] w-full items-center justify-center rounded-2xl border border-slate-800 bg-abyss/70 font-mono text-xs text-slate-400">
        Loading 3D Neutron Star...
      </div>
    ),
  }
);

interface StarExplorerProps {
  profile: StarProfileResponse;
  epsDomain: { eps_min_mev: number; eps_max_mev: number };
}

export function StarExplorer({ profile, epsDomain }: StarExplorerProps) {
  const densityNorm = useMemo(() => {
    const lo = Math.log10(epsDomain.eps_min_mev);
    const hi = Math.log10(epsDomain.eps_max_mev);
    const cur = Math.log10(Math.max(profile.eps_c_mev, epsDomain.eps_min_mev));
    return Math.max(0, Math.min(1, (cur - lo) / Math.max(hi - lo, 0.01)));
  }, [profile.eps_c_mev, epsDomain]);

  // Subtle radius-coupled scale [0.85 .. 1.15]
  const starScale = useMemo(() => {
    const r = profile.rk45.radius_km;
    return Math.max(0.84, Math.min(1.16, 0.65 + (r / 12.5) * 0.35));
  }, [profile.rk45.radius_km]);

  const massTraces = useMemo(
    () => [
      {
        x: profile.pinn.r_km,
        y: profile.pinn.mass_msun,
        mode: "lines",
        name: "PINN",
        line: { color: "#22d3ee", width: 2.3 },
        type: "scatter",
      },
      {
        x: profile.rk45.r_km,
        y: profile.rk45.mass_msun,
        mode: "lines",
        name: "RK45 (inferred EoS)",
        line: { color: "#10b981", width: 2.2, dash: "dash" },
        type: "scatter",
      },
    ],
    [profile]
  );

  const pressureTraces = useMemo(
    () => [
      {
        x: profile.pinn.r_km,
        y: profile.pinn.pressure_mev,
        mode: "lines",
        name: "PINN",
        line: { color: "#22d3ee", width: 2.3 },
        type: "scatter",
      },
      {
        x: profile.rk45.r_km,
        y: profile.rk45.pressure_mev,
        mode: "lines",
        name: "RK45 (inferred EoS)",
        line: { color: "#10b981", width: 2.2, dash: "dash" },
        type: "scatter",
      },
    ],
    [profile]
  );

  const epsTraces = useMemo(
    () => [
      {
        x: profile.pinn.r_km,
        y: profile.pinn.eps_mev,
        mode: "lines",
        name: "PINN",
        line: { color: "#22d3ee", width: 2.3 },
        type: "scatter",
      },
      {
        x: profile.rk45.r_km,
        y: profile.rk45.eps_mev,
        mode: "lines",
        name: "RK45 (inferred EoS)",
        line: { color: "#10b981", width: 2.2, dash: "dash" },
        type: "scatter",
      },
    ],
    [profile]
  );

  const relDiffTraces = useMemo(
    () => [
      {
        x: profile.relative_diff.r_tilde,
        y: profile.relative_diff.rel_diff_m,
        mode: "lines",
        name: "m(r)",
        line: { color: "#22d3ee", width: 2 },
        type: "scatter",
      },
      {
        x: profile.relative_diff.r_tilde,
        y: profile.relative_diff.rel_diff_p,
        mode: "lines",
        name: "P(r)",
        line: { color: "#818cf8", width: 2 },
        type: "scatter",
      },
      {
        x: profile.relative_diff.r_tilde,
        y: profile.relative_diff.rel_diff_eps,
        mode: "lines",
        name: "ε(r)",
        line: { color: "#f59e0b", width: 2 },
        type: "scatter",
      },
    ],
    [profile]
  );

  return (
    <div className="space-y-6">
      {/* PINN vs RK45 metric strip */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="lab-panel rounded-xl p-4">
          <div className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
            Stellar Mass — PINN
          </div>
          <div className="mt-1.5 text-2xl font-semibold text-cyanbright">
            <AnimatedNumber value={profile.pinn.total_mass_msun} decimals={3} suffix=" M☉" />
          </div>
        </div>
        <div className="lab-panel rounded-xl p-4">
          <div className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
            Stellar Mass — RK45
          </div>
          <div className="mt-1.5 flex items-baseline justify-between">
            <span className="text-2xl font-semibold text-emeraldtruth">
              <AnimatedNumber value={profile.rk45.total_mass_msun} decimals={3} suffix=" M☉" />
            </span>
            <span className="font-mono text-[11px] text-slate-400">
              Δ {profile.deltas.delta_m_msun >= 0 ? "+" : ""}
              {profile.deltas.delta_m_msun.toFixed(3)}
            </span>
          </div>
        </div>
        <div className="lab-panel rounded-xl p-4">
          <div className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
            Stellar Radius — PINN
          </div>
          <div className="mt-1.5 text-2xl font-semibold text-cyanbright">
            <AnimatedNumber value={profile.pinn.radius_km} decimals={2} suffix=" km" />
          </div>
        </div>
        <div className="lab-panel rounded-xl p-4">
          <div className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
            Stellar Radius — RK45
          </div>
          <div className="mt-1.5 flex items-baseline justify-between">
            <span className="text-2xl font-semibold text-emeraldtruth">
              <AnimatedNumber value={profile.rk45.radius_km} decimals={2} suffix=" km" />
            </span>
            <span className="font-mono text-[11px] text-slate-400">
              Δ {profile.deltas.delta_r_km >= 0 ? "+" : ""}
              {profile.deltas.delta_r_km.toFixed(2)} km
            </span>
          </div>
        </div>
      </div>

      {/* 3D Neutron Star + Real Backend Radial Heatmap */}
      <div className="grid gap-6 lg:grid-cols-12">
        <div className="lg:col-span-7">
          <NeutronStar3D
            densityNorm={densityNorm}
            starScale={starScale}
            heightClass="h-[360px]"
            telemetry={{
              massMsun: profile.pinn.total_mass_msun,
              radiusKm: profile.pinn.radius_km,
              epsCMeV: profile.eps_c_mev,
              compactness: profile.pinn.compactness,
            }}
          />
        </div>
        <div className="lg:col-span-5">
          <RadialHeatmap profile={profile} />
        </div>
      </div>

      {/* Three internal radial profiles */}
      <div className="grid gap-5 lg:grid-cols-3">
        <div className="lab-panel rounded-2xl p-4">
          <h3 className="font-display text-sm font-semibold text-white">Enclosed Mass m(r)</h3>
          <PlotlyChart
            data={massTraces}
            height={280}
            layout={{
              margin: { l: 52, r: 16, t: 24, b: 46 },
              xaxis: { title: "r [km]" },
              yaxis: { title: "m(r) [M☉]" },
              legend: { x: 0.04, y: 0.96, xanchor: "left", yanchor: "top" },
            }}
          />
        </div>

        <div className="lab-panel rounded-2xl p-4">
          <h3 className="font-display text-sm font-semibold text-white">Pressure Profile P(r)</h3>
          <PlotlyChart
            data={pressureTraces}
            height={280}
            layout={{
              margin: { l: 56, r: 16, t: 24, b: 46 },
              xaxis: { title: "r [km]" },
              yaxis: { title: "P(r) [MeV fm⁻³]", type: "log" },
              showlegend: false,
            }}
          />
        </div>

        <div className="lab-panel rounded-2xl p-4">
          <h3 className="font-display text-sm font-semibold text-white">Energy Density ε(r)</h3>
          <PlotlyChart
            data={epsTraces}
            height={280}
            layout={{
              margin: { l: 56, r: 16, t: 24, b: 46 },
              xaxis: { title: "r [km]" },
              yaxis: { title: "ε(r) [MeV fm⁻³]", type: "log" },
              showlegend: false,
            }}
          />
        </div>
      </div>

      {/* Relative difference PINN vs RK45 */}
      <div className="lab-panel rounded-2xl p-5">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="font-display text-base font-semibold text-white">
              PINN vs RK45 Relative Difference (Same Inferred EoS)
            </h3>
            <p className="font-mono text-[11px] text-slate-400">
              |y_PINN(r̃) − y_RK45(r̃)| / max|y_RK45| · Member: {profile.member_label} · ε_c ={" "}
              {profile.eps_c_mev.toFixed(1)} MeV/fm³
            </p>
          </div>
        </div>
        <PlotlyChart
          data={relDiffTraces}
          height={290}
          layout={{
            xaxis: { title: "Normalized Radius r̃ = r / R★" },
            yaxis: { title: "Relative Difference", type: "log" },
            legend: { orientation: "h", x: 0.02, y: 1.08 },
          }}
        />
      </div>
    </div>
  );
}
