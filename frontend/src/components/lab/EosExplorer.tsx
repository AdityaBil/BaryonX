"use client";

import { useMemo } from "react";
import type { EosResponse } from "@/lib/types";
import { PlotlyChart } from "@/components/PlotlyChart";
import { AnimatedNumber } from "@/components/AnimatedNumber";

interface EosExplorerProps {
  eos: EosResponse;
  memberLabel: string;
}

export function EosExplorer({ eos, memberLabel }: EosExplorerProps) {
  const pressureTraces = useMemo(() => {
    const traces: Record<string, any>[] = [];
    const x = eos.eps_mev;

    if (eos.is_ensemble) {
      traces.push({
        x: [...x, ...[...x].reverse()],
        y: [...eos.pressure_mev.hi95, ...[...eos.pressure_mev.lo95].reverse()],
        fill: "toself",
        fillcolor: "rgba(34, 211, 238, 0.12)",
        line: { color: "transparent" },
        name: "PINN 95% band",
        hoverinfo: "skip",
        type: "scatter",
      });
      traces.push({
        x: [...x, ...[...x].reverse()],
        y: [...eos.pressure_mev.hi68, ...[...eos.pressure_mev.lo68].reverse()],
        fill: "toself",
        fillcolor: "rgba(34, 211, 238, 0.25)",
        line: { color: "transparent" },
        name: "PINN 68% band",
        hoverinfo: "skip",
        type: "scatter",
      });
    }

    traces.push({
      x,
      y: eos.pressure_mev.med,
      mode: "lines",
      name: eos.is_ensemble ? "PINN median" : "PINN",
      line: { color: "#22d3ee", width: 2.4 },
      hovertemplate: "ε = %{x:.1f} MeV/fm³<br>P = %{y:.2f} MeV/fm³<extra>PINN</extra>",
      type: "scatter",
    });

    if (eos.member_pressure_mev) {
      traces.push({
        x,
        y: eos.member_pressure_mev,
        mode: "lines",
        name: `Member (${memberLabel})`,
        line: { color: "#818cf8", width: 1.8, dash: "dot" },
        type: "scatter",
      });
    }

    if (eos.truth_pressure_mev) {
      traces.push({
        x,
        y: eos.truth_pressure_mev,
        mode: "lines",
        name: "Ground truth",
        line: { color: "#f59e0b", width: 2.2, dash: "dash" },
        hovertemplate: "ε = %{x:.1f} MeV/fm³<br>P_true = %{y:.2f} MeV/fm³<extra>Truth</extra>",
        type: "scatter",
      });
    }

    return traces;
  }, [eos, memberLabel]);

  const cs2Traces = useMemo(() => {
    const traces: Record<string, any>[] = [];
    const x = eos.eps_over_sat;

    if (eos.is_ensemble) {
      traces.push({
        x: [...x, ...[...x].reverse()],
        y: [...eos.cs2.hi95, ...[...eos.cs2.lo95].reverse()],
        fill: "toself",
        fillcolor: "rgba(129, 140, 248, 0.14)",
        line: { color: "transparent" },
        name: "PINN 95% band",
        hoverinfo: "skip",
        type: "scatter",
      });
      traces.push({
        x: [...x, ...[...x].reverse()],
        y: [...eos.cs2.hi68, ...[...eos.cs2.lo68].reverse()],
        fill: "toself",
        fillcolor: "rgba(129, 140, 248, 0.28)",
        line: { color: "transparent" },
        name: "PINN 68% band",
        hoverinfo: "skip",
        type: "scatter",
      });
    }

    traces.push({
      x,
      y: eos.cs2.med,
      mode: "lines",
      name: eos.is_ensemble ? "PINN median" : "PINN",
      line: { color: "#22d3ee", width: 2.4 },
      hovertemplate: "ε/ε_sat = %{x:.2f}<br>c_s² = %{y:.4f}<extra>PINN</extra>",
      type: "scatter",
    });

    if (eos.member_cs2) {
      traces.push({
        x,
        y: eos.member_cs2,
        mode: "lines",
        name: `Member (${memberLabel})`,
        line: { color: "#a78bfa", width: 1.8, dash: "dot" },
        type: "scatter",
      });
    }

    if (eos.truth_cs2) {
      traces.push({
        x,
        y: eos.truth_cs2,
        mode: "lines",
        name: "Ground truth",
        line: { color: "#f59e0b", width: 2.2, dash: "dash" },
        hovertemplate: "ε/ε_sat = %{x:.2f}<br>c_s² (truth) = %{y:.4f}<extra>Truth</extra>",
        type: "scatter",
      });
    }

    return traces;
  }, [eos, memberLabel]);

  return (
    <div className="space-y-6">
      {/* KPI telemetry strip */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="lab-panel rounded-xl p-4">
          <div className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
            Selected Central Density ε_c
          </div>
          <div className="mt-1.5 text-2xl font-semibold text-plasma">
            <AnimatedNumber value={eos.selected_eps_c_mev} decimals={1} suffix=" MeV/fm³" />
          </div>
        </div>
        <div className="lab-panel rounded-xl p-4">
          <div className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
            Normalized Density ε_c / ε_sat
          </div>
          <div className="mt-1.5 text-2xl font-semibold text-slate-100">
            <AnimatedNumber value={eos.selected_eps_c_over_sat} decimals={2} suffix=" × ε_sat" />
          </div>
        </div>
        <div className="lab-panel rounded-xl p-4">
          <div className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
            Pressure P(ε_c)
          </div>
          <div className="mt-1.5 text-2xl font-semibold text-cyanbright">
            <AnimatedNumber value={eos.selected_pressure_mev} decimals={1} suffix=" MeV/fm³" />
          </div>
        </div>
        <div className="lab-panel rounded-xl p-4">
          <div className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
            Sound Speed Squared c_s²(ε_c)
          </div>
          <div className="mt-1.5 text-2xl font-semibold text-violetflux">
            <AnimatedNumber value={eos.selected_cs2} decimals={3} suffix=" c²" />
          </div>
        </div>
      </div>

      {/* Charts */}
      <div className="grid gap-6 xl:grid-cols-2">
        <div className="lab-panel rounded-2xl p-5">
          <div className="mb-2 flex items-center justify-between">
            <div>
              <h3 className="font-display text-base font-semibold text-white">
                Equation of State — P(ε)
              </h3>
              <p className="font-mono text-[11px] text-slate-400">
                Log–log pressure vs energy density with selected ε_c marker
              </p>
            </div>
          </div>
          <PlotlyChart
            data={pressureTraces}
            height={390}
            layout={{
              xaxis: { title: "ε [MeV fm⁻³]", type: "log" },
              yaxis: { title: "P [MeV fm⁻³]", type: "log" },
              legend: { x: 0.02, y: 0.98, xanchor: "left", yanchor: "top" },
              shapes: [
                {
                  type: "line",
                  x0: eos.selected_eps_c_mev,
                  x1: eos.selected_eps_c_mev,
                  y0: 0,
                  y1: 1,
                  yref: "paper",
                  line: { color: "rgba(245, 158, 11, 0.7)", width: 1.5, dash: "dot" },
                },
              ],
            }}
          />
        </div>

        <div className="lab-panel rounded-2xl p-5">
          <div className="mb-2 flex items-center justify-between">
            <div>
              <h3 className="font-display text-base font-semibold text-white">
                Squared Sound Speed — c_s²(ε / ε_sat)
              </h3>
              <p className="font-mono text-[11px] text-slate-400">
                Conformal limit (1/3) &amp; causal boundary (c_s² = 1)
              </p>
            </div>
          </div>
          <PlotlyChart
            data={cs2Traces}
            height={390}
            layout={{
              xaxis: { title: "ε / ε_sat", type: "log" },
              yaxis: { title: "c_s² = dP / dε" },
              legend: { x: 0.02, y: 0.98, xanchor: "left", yanchor: "top" },
              shapes: [
                {
                  type: "line",
                  x0: 0,
                  x1: 1,
                  xref: "paper",
                  y0: eos.constants.conformal_cs2,
                  y1: eos.constants.conformal_cs2,
                  line: { color: "rgba(148, 163, 184, 0.55)", width: 1.3, dash: "dot" },
                },
                {
                  type: "line",
                  x0: 0,
                  x1: 1,
                  xref: "paper",
                  y0: eos.constants.causal_cs2,
                  y1: eos.constants.causal_cs2,
                  line: { color: "rgba(244, 63, 94, 0.85)", width: 1.5, dash: "dashdot" },
                },
                {
                  type: "line",
                  x0: eos.selected_eps_c_over_sat,
                  x1: eos.selected_eps_c_over_sat,
                  y0: 0,
                  y1: 1,
                  yref: "paper",
                  line: { color: "rgba(245, 158, 11, 0.7)", width: 1.5, dash: "dot" },
                },
              ],
              annotations: [
                {
                  x: 0.99,
                  xref: "paper",
                  y: 1.0,
                  text: "Causal c_s² = 1",
                  showarrow: false,
                  xanchor: "right",
                  yanchor: "bottom",
                  font: { size: 10, color: "#fb7185" },
                },
                {
                  x: 0.99,
                  xref: "paper",
                  y: 1 / 3,
                  text: "Conformal 1/3",
                  showarrow: false,
                  xanchor: "right",
                  yanchor: "bottom",
                  font: { size: 10, color: "#94a3b8" },
                },
              ],
            }}
          />
        </div>
      </div>
    </div>
  );
}
