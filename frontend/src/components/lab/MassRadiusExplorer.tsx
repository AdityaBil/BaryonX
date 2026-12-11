"use client";

import { useMemo } from "react";
import type { MassRadiusResponse } from "@/lib/types";
import { PlotlyChart } from "@/components/PlotlyChart";
import { AnimatedNumber } from "@/components/AnimatedNumber";

const PULSAR_COLORS = ["#38bdf8", "#a78bfa", "#f59e0b", "#34d399"];

interface MassRadiusExplorerProps {
  mr: MassRadiusResponse;
}

const finite = (v: number | null | undefined): v is number =>
  typeof v === "number" && Number.isFinite(v);

export function MassRadiusExplorer({ mr }: MassRadiusExplorerProps) {
  // Axis limits follow the data instead of fixed limits, so no curve or
  // observation ellipse is clipped for unusual runs (e.g. the mock NICER preset).
  const axisRanges = useMemo(() => {
    const rVals = [
      ...mr.pinn_radius_band_km.lo95,
      ...mr.pinn_radius_band_km.hi95,
      ...mr.pinn_radius_band_km.med,
      ...mr.rk45_curve.radius_km,
      ...(mr.truth_curve?.radius_km ?? []),
      ...(mr.synthetic_observations?.map((o) => o.radius_km) ?? []),
      ...(mr.nicer_contours?.flatMap((c) => c.r_grid) ?? []),
    ].filter(finite);
    const mVals = [
      ...mr.m_grid_msun,
      ...mr.rk45_curve.mass_msun,
      ...(mr.truth_curve?.mass_msun ?? []),
      ...(mr.synthetic_observations?.map((o) => o.mass_msun) ?? []),
      ...(mr.nicer_contours?.flatMap((c) => c.m_grid) ?? []),
    ].filter(finite);

    const rLo = rVals.length ? Math.max(4.0, Math.min(...rVals) - 0.5) : 8.5;
    const rHi = rVals.length ? Math.min(25.0, Math.max(...rVals) + 0.7) : 16.5;
    const mLo = mVals.length ? Math.max(0.0, Math.min(...mVals) - 0.15) : 0.7;
    const mHi = mVals.length ? Math.min(3.0, Math.max(...mVals) + 0.15) : 2.45;

    return {
      xaxis: [rLo, Math.max(rHi, rLo + 0.5)] as [number, number],
      yaxis: [mLo, Math.max(mHi, mLo + 0.2)] as [number, number],
    };
  }, [mr]);

  const traces = useMemo(() => {
    const out: Record<string, any>[] = [];

    // 1. PINN 95% & 68% horizontal radius bands vs mass
    if (mr.is_ensemble) {
      const m = mr.m_grid_msun;
      const b = mr.pinn_radius_band_km;
      out.push({
        x: [...b.hi95, ...[...b.lo95].reverse()],
        y: [...m, ...[...m].reverse()],
        fill: "toself",
        fillcolor: "rgba(34, 211, 238, 0.13)",
        line: { color: "transparent" },
        name: "PINN 95% band",
        hoverinfo: "skip",
        type: "scatter",
      });
      out.push({
        x: [...b.hi68, ...[...b.lo68].reverse()],
        y: [...m, ...[...m].reverse()],
        fill: "toself",
        fillcolor: "rgba(34, 211, 238, 0.26)",
        line: { color: "transparent" },
        name: "PINN 68% band",
        hoverinfo: "skip",
        type: "scatter",
      });
    }

    // 2. PINN median M-R
    out.push({
      x: mr.pinn_radius_band_km.med,
      y: mr.m_grid_msun,
      mode: "lines",
      name: mr.is_ensemble ? "PINN median" : "PINN",
      line: { color: "#22d3ee", width: 2.5 },
      hovertemplate: "R = %{x:.2f} km<br>M = %{y:.3f} M☉<extra>PINN</extra>",
      type: "scatter",
    });

    // 3. RK45 forward-validated curve
    out.push({
      x: mr.rk45_curve.radius_km,
      y: mr.rk45_curve.mass_msun,
      customdata: mr.rk45_curve.eps_c_mev,
      mode: "lines",
      name: "Inferred EoS (RK45)",
      line: { color: "#10b981", width: 2.3, dash: "dashdot" },
      hovertemplate:
        "R = %{x:.2f} km<br>M = %{y:.3f} M☉<br>ε_c = %{customdata:.0f} MeV/fm³<extra>RK45</extra>",
      type: "scatter",
    });

    // 4. Ground truth curve (synthetic benchmarks)
    if (mr.truth_curve) {
      out.push({
        x: mr.truth_curve.radius_km,
        y: mr.truth_curve.mass_msun,
        mode: "lines",
        name: "Ground truth",
        line: { color: "#f59e0b", width: 2.2, dash: "dash" },
        hovertemplate: "R = %{x:.2f} km<br>M = %{y:.3f} M☉<extra>Truth</extra>",
        type: "scatter",
      });
    }

    // 5. Synthetic observations + 1σ & 2σ covariance ellipses
    if (mr.synthetic_observations && mr.synthetic_observations.length > 0) {
      const e1x: (number | null)[] = [];
      const e1y: (number | null)[] = [];
      const e2x: (number | null)[] = [];
      const e2y: (number | null)[] = [];

      mr.synthetic_observations.forEach((obs) => {
        e1x.push(...obs.ellipse_1sigma_r, null);
        e1y.push(...obs.ellipse_1sigma_m, null);
        e2x.push(...obs.ellipse_2sigma_r, null);
        e2y.push(...obs.ellipse_2sigma_m, null);
      });

      out.push({
        x: e2x,
        y: e2y,
        mode: "lines",
        line: { color: "rgba(148, 163, 184, 0.22)", width: 0.9 },
        name: "Synthetic 2σ ellipses",
        hoverinfo: "skip",
        type: "scatter",
      });
      out.push({
        x: e1x,
        y: e1y,
        mode: "lines",
        line: { color: "rgba(148, 163, 184, 0.42)", width: 1.0 },
        name: "Synthetic 1σ ellipses",
        hoverinfo: "skip",
        type: "scatter",
      });
      out.push({
        x: mr.synthetic_observations.map((o) => o.radius_km),
        y: mr.synthetic_observations.map((o) => o.mass_msun),
        mode: "markers",
        name: "Synthetic (M, R) stars",
        marker: { color: "#e2e8f0", size: 5, line: { color: "#04060d", width: 0.8 } },
        hovertemplate: "R = %{x:.2f} km<br>M = %{y:.3f} M☉<extra>Synthetic Data</extra>",
        type: "scatter",
      });
    }

    // 6. NICER mock posterior 68% & 95% KDE contours
    if (mr.nicer_contours && mr.nicer_contours.length > 0) {
      mr.nicer_contours.forEach((c, idx) => {
        const col = PULSAR_COLORS[idx % PULSAR_COLORS.length];
        out.push({
          type: "contour",
          x: c.r_grid,
          y: c.m_grid,
          z: c.z_grid,
          name: `PSR ${c.pulsar} (mock 68%/95%)`,
          showscale: false,
          contours: {
            coloring: "none",
            start: c.level_95,
            end: c.level_68,
            size: Math.max(c.level_68 - c.level_95, 1e-9),
          },
          line: { color: col, width: 1.8 },
          hoverinfo: "skip",
        });
        out.push({
          x: c.sample_r,
          y: c.sample_m,
          mode: "markers",
          name: `PSR ${c.pulsar} (mock samples)`,
          marker: { color: col, size: 3, opacity: 0.25 },
          hovertemplate: `PSR ${c.pulsar} (mock)<br>R = %{x:.2f} km<br>M = %{y:.3f} M☉<extra></extra>`,
          type: "scatter",
        });
      });
    }

    return out;
  }, [mr]);

  return (
    <div className="space-y-6">
      {/* Key M-R observable cards */}
      <div className={`grid gap-4 sm:grid-cols-2 ${mr.summaries.truth ? "lg:grid-cols-3" : "lg:grid-cols-2"}`}>
        <div className="lab-panel rounded-xl p-5">
          <div className="font-mono text-[10px] uppercase tracking-wider text-cyanpulse">
            PINN Surrogate ({mr.member})
          </div>
          <div className="mt-3 grid grid-cols-2 gap-4">
            <div>
              <div className="font-mono text-[10px] text-slate-400">R₁.₄</div>
              <div className="mt-1 text-xl font-semibold text-cyanbright">
                <AnimatedNumber value={mr.summaries.pinn.r_14_km} decimals={2} suffix=" km" />
              </div>
            </div>
            <div>
              <div className="font-mono text-[10px] text-slate-400">M_max</div>
              <div className="mt-1 text-xl font-semibold text-cyanbright">
                <AnimatedNumber value={mr.summaries.pinn.m_max_msun} decimals={3} suffix=" M☉" />
              </div>
            </div>
          </div>
        </div>

        <div className="lab-panel rounded-xl p-5">
          <div className="font-mono text-[10px] uppercase tracking-wider text-emeraldtruth">
            Forward-Validated RK45 (Median EoS)
          </div>
          <div className="mt-3 grid grid-cols-2 gap-4">
            <div>
              <div className="font-mono text-[10px] text-slate-400">R₁.₄</div>
              <div className="mt-1 text-xl font-semibold text-emeraldtruth">
                <AnimatedNumber value={mr.summaries.rk45.r_14_km} decimals={2} suffix=" km" />
              </div>
            </div>
            <div>
              <div className="font-mono text-[10px] text-slate-400">M_max</div>
              <div className="mt-1 text-xl font-semibold text-emeraldtruth">
                <AnimatedNumber value={mr.summaries.rk45.m_max_msun} decimals={3} suffix=" M☉" />
              </div>
            </div>
          </div>
        </div>

        {mr.summaries.truth && (
          <div className="lab-panel rounded-xl p-5">
            <div className="font-mono text-[10px] uppercase tracking-wider text-plasma">
              Ground Truth (Analytical EoS)
            </div>
            <div className="mt-3 grid grid-cols-2 gap-4">
              <div>
                <div className="font-mono text-[10px] text-slate-400">R₁.₄</div>
                <div className="mt-1 text-xl font-semibold text-plasma">
                  <AnimatedNumber value={mr.summaries.truth.r_14_km} decimals={2} suffix=" km" />
                </div>
              </div>
              <div>
                <div className="font-mono text-[10px] text-slate-400">M_max</div>
                <div className="mt-1 text-xl font-semibold text-plasma">
                  <AnimatedNumber value={mr.summaries.truth.m_max_msun} decimals={3} suffix=" M☉" />
                </div>
              </div>
            </div>
            {mr.rk45_vs_truth_deltas && (
              <div className="mt-3 border-t border-slate-800/80 pt-2 font-mono text-[11px] text-slate-400">
                RK45 − Truth: ΔR₁.₄ = {mr.rk45_vs_truth_deltas.delta_r_14_km >= 0 ? "+" : ""}
                {mr.rk45_vs_truth_deltas.delta_r_14_km.toFixed(2)} km · ΔM_max ={" "}
                {mr.rk45_vs_truth_deltas.delta_m_max_msun >= 0 ? "+" : ""}
                {mr.rk45_vs_truth_deltas.delta_m_max_msun.toFixed(3)} M☉
              </div>
            )}
          </div>
        )}
      </div>

      {/* Main M-R Plotly Diagram */}
      <div className="lab-panel rounded-2xl p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="font-display text-base font-semibold text-white">
              Neutron-Star Mass–Radius Relation M(R)
            </h3>
            <p className="font-mono text-[11px] text-slate-400">
              Hover over the RK45 curve to inspect central density ε_c along the stable branch
            </p>
          </div>
        </div>
        <PlotlyChart
          data={traces}
          height={480}
          layout={{
            xaxis: { title: "Radius R [km]", range: axisRanges.xaxis },
            yaxis: { title: "Mass M [M☉]", range: axisRanges.yaxis },
            legend: { x: 0.01, y: 0.02, xanchor: "left", yanchor: "bottom" },
          }}
        />
      </div>
    </div>
  );
}
