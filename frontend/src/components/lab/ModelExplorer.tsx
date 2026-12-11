"use client";

import { useState } from "react";
import { AlertTriangle, CheckCircle2, ChevronDown, ChevronUp, ShieldCheck } from "lucide-react";
import type { CheckpointName, ExperimentDetail, ExperimentSummary } from "@/lib/types";

interface ModelExplorerProps {
  experiments: ExperimentSummary[];
  selectedId: string;
  checkpoint: CheckpointName;
  detail: ExperimentDetail | null;
  onSelectExperiment: (id: string) => void;
}

export function ModelExplorer({
  experiments,
  selectedId,
  checkpoint,
  detail,
  onSelectExperiment,
}: ModelExplorerProps) {
  const [showConfig, setShowConfig] = useState(false);

  const metrics = detail?.metrics;
  const causalityList: any[] = Array.isArray(metrics?.causality) ? metrics.causality : [];
  const fvMedian = metrics?.forward_validated?.median;
  const fvMean = metrics?.forward_validated?.member_mean;
  const gapRep = metrics?.consistency_gap?.representative;
  const bench = metrics?.benchmark;

  return (
    <div className="space-y-6">
      {/* Experiment Preset Grid */}
      <div>
        <div className="mb-3 flex items-center justify-between">
          <div>
            <h3 className="font-display text-base font-semibold text-white">
              Pretrained Experiment Registry
            </h3>
            <p className="font-mono text-[11px] text-slate-400">
              Select a bundled checkpoint ensemble to inspect (pretrained inference — does not trigger training)
            </p>
          </div>
        </div>

        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {experiments.map((exp) => {
            const active = exp.id === selectedId;
            return (
              <button
                key={exp.id}
                type="button"
                onClick={() => onSelectExperiment(exp.id)}
                className={`lab-panel text-left transition-all rounded-2xl p-5 ${
                  active
                    ? "lab-panel-accent ring-1 ring-cyanpulse/50"
                    : "hover:border-slate-700"
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <span className="font-display text-sm font-semibold text-white">
                    {exp.name}
                  </span>
                  {exp.is_mock_data ? (
                    <span className="shrink-0 rounded-full border border-plasma/40 bg-plasma/15 px-2 py-0.5 font-mono text-[10px] text-plasma">
                      Mock Data
                    </span>
                  ) : (
                    <span className="shrink-0 rounded-full border border-cyanpulse/30 bg-cyanpulse/10 px-2 py-0.5 font-mono text-[10px] text-cyanbright">
                      {exp.eos_mode}
                    </span>
                  )}
                </div>

                <p className="mt-2 line-clamp-3 text-xs leading-relaxed text-slate-400">
                  {exp.description}
                </p>

                <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-slate-800/80 pt-3 font-mono text-[10px] text-slate-400">
                  <span className="rounded bg-abyss px-2 py-0.5 text-slate-300">
                    K={exp.n_members} members
                  </span>
                  <span className="rounded bg-abyss px-2 py-0.5 text-slate-300">
                    {exp.available_checkpoints.join(" / ")}
                  </span>
                  {active && (
                    <span className="ml-auto inline-flex items-center gap-1 text-cyanbright">
                      <CheckCircle2 className="h-3 w-3" /> Active
                    </span>
                  )}
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Selected Experiment Precomputed Evaluation Metrics */}
      {detail && (
        <div className="space-y-6">
          {detail.is_mock_data && detail.mock_notice && (
            <div className="flex items-start gap-3 rounded-xl border border-plasma/40 bg-plasma/10 p-4 text-xs text-amber-200">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-plasma" />
              <div>
                <div className="font-mono font-semibold uppercase tracking-wider text-plasma">
                  Mock NICER Pipeline Demonstration
                </div>
                <p className="mt-1 text-slate-300">{detail.mock_notice}</p>
              </div>
            </div>
          )}

          {metrics && (
            <div className="grid gap-6 lg:grid-cols-2">
              {/* Forward-Validated RK45 Accuracy */}
              <div className="lab-panel rounded-2xl p-5">
                <div className="flex items-center gap-2 font-mono text-[10px] uppercase tracking-wider text-emeraldtruth">
                  <ShieldCheck className="h-3.5 w-3.5" />
                  Precomputed Evaluation ({checkpoint})
                </div>
                <h4 className="mt-1 font-display text-base font-semibold text-white">
                  Forward-Validated RK45 &amp; Consistency Audit
                </h4>

                <div className="mt-4 space-y-2.5 font-mono text-xs">
                  {fvMedian && (
                    <>
                      <div className="flex justify-between border-b border-slate-800/70 pb-1.5">
                        <span className="text-slate-400">RK45 Median R(M) Rel L2</span>
                        <span className="text-cyanbright">
                          {Number(fvMedian.r_of_m_rel_l2).toFixed(4)}
                        </span>
                      </div>
                      <div className="flex justify-between border-b border-slate-800/70 pb-1.5">
                        <span className="text-slate-400">RK45 Median |ΔR₁.₄|</span>
                        <span className="text-slate-100">
                          {Number(fvMedian.delta_r_14_km ?? fvMedian["delta_r_1.4_km"]).toFixed(3)} km
                        </span>
                      </div>
                      <div className="flex justify-between border-b border-slate-800/70 pb-1.5">
                        <span className="text-slate-400">RK45 Median |ΔM_max|</span>
                        <span className="text-slate-100">
                          {Number(fvMedian.delta_m_max).toFixed(4)} M☉
                        </span>
                      </div>
                      <div className="flex justify-between border-b border-slate-800/70 pb-1.5">
                        <span className="text-slate-400">RK45 P(ε) Rel L2 (data range)</span>
                        <span className="text-slate-100">
                          {Number(fvMedian.p_rel_l2_data_range).toFixed(4)}
                        </span>
                      </div>
                    </>
                  )}
                  {fvMean && (
                    <div className="flex justify-between border-b border-slate-800/70 pb-1.5">
                      <span className="text-slate-400">Member Mean M-grid Coverage</span>
                      <span className="text-emeraldtruth">
                        {(Number(fvMean.m_grid_coverage) * 100).toFixed(1)}%
                      </span>
                    </div>
                  )}
                  {gapRep && (
                    <div className="flex justify-between border-b border-slate-800/70 pb-1.5">
                      <span className="text-slate-400">Consistency Gap (Rep. Member)</span>
                      <span className="text-violetflux">{Number(gapRep.score).toFixed(3)}</span>
                    </div>
                  )}
                  {bench && (
                    <div className="flex justify-between">
                      <span className="text-slate-400">
                        Inference Speedup ({bench.n_stars} stars)
                      </span>
                      <span className="text-plasma">{Math.round(bench.speedup)}×</span>
                    </div>
                  )}
                </div>
              </div>

              {/* Per-Member Causality Audit */}
              <div className="lab-panel rounded-2xl p-5">
                <div className="font-mono text-[10px] uppercase tracking-wider text-cyanpulse">
                  Physical Constraints Check
                </div>
                <h4 className="mt-1 font-display text-base font-semibold text-white">
                  Per-Member Sound Speed &amp; Causality Audit
                </h4>

                <div className="mt-4 overflow-x-auto">
                  <table className="w-full text-left font-mono text-xs">
                    <thead>
                      <tr className="border-b border-slate-800 text-[10px] uppercase text-slate-500">
                        <th className="py-2 pr-3">Member</th>
                        <th className="py-2 pr-3">c_s² min</th>
                        <th className="py-2 pr-3">c_s² max</th>
                        <th className="py-2 pr-3">Acausal</th>
                        <th className="py-2">Monotone</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60">
                      {causalityList.map((row, idx) => (
                        <tr key={idx}>
                          <td className="py-2 pr-3 text-slate-300">
                            {detail.members[idx] || `member_${idx}`}
                          </td>
                          <td className="py-2 pr-3 text-slate-300">
                            {Number(row.cs2_min).toFixed(4)}
                          </td>
                          <td
                            className={`py-2 pr-3 ${
                              Number(row.cs2_max) > 1.0 ? "text-crimsoncausal font-semibold" : "text-cyanbright"
                            }`}
                          >
                            {Number(row.cs2_max).toFixed(3)}
                          </td>
                          <td
                            className={`py-2 pr-3 ${
                              Number(row.frac_acausal) > 0 ? "text-crimsoncausal" : "text-emeraldtruth"
                            }`}
                          >
                            {Number(row.frac_acausal).toFixed(3)}
                          </td>
                          <td className="py-2 text-emeraldtruth">
                            {row.p_monotone ? "True" : "False"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}

          {/* Expandable YAML Configuration Inspector */}
          <div className="lab-panel rounded-2xl p-5">
            <button
              type="button"
              onClick={() => setShowConfig((v) => !v)}
              className="flex w-full items-center justify-between text-left"
            >
              <div>
                <div className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
                  Configuration Artifact ({detail.config_path})
                </div>
                <div className="mt-0.5 font-display text-sm font-semibold text-white">
                  Inspect Model &amp; Training Hyperparameters
                </div>
              </div>
              {showConfig ? (
                <ChevronUp className="h-4 w-4 text-slate-400" />
              ) : (
                <ChevronDown className="h-4 w-4 text-slate-400" />
              )}
            </button>
            {showConfig && (
              <pre className="mt-4 max-h-80 overflow-auto rounded-xl border border-slate-800 bg-void/90 p-4 font-mono text-[11px] leading-relaxed text-slate-300">
                {JSON.stringify(detail.config, null, 2)}
              </pre>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
