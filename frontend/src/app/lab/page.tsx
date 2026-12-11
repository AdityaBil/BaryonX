"use client";

import { useEffect, useMemo, useState } from "react";
import { motion } from "framer-motion";
import {
  Activity,
  AlertTriangle,
  Database,
  Gauge,
  Layers,
  Orbit,
  RefreshCw,
  Sliders,
} from "lucide-react";
import {
  IS_STATIC_MODE,
  fetchEos,
  fetchExperimentDetail,
  fetchExperiments,
  fetchMassRadius,
  fetchStarProfile,
} from "@/lib/api";
import type {
  CheckpointName,
  EosResponse,
  ExperimentDetail,
  ExperimentSummary,
  MassRadiusResponse,
  StarProfileResponse,
} from "@/lib/types";
import { AnimatedNumber } from "@/components/AnimatedNumber";
import { EosExplorer } from "@/components/lab/EosExplorer";
import { StarExplorer } from "@/components/lab/StarExplorer";
import { MassRadiusExplorer } from "@/components/lab/MassRadiusExplorer";
import { ModelExplorer } from "@/components/lab/ModelExplorer";

type LabTab = "overview" | "eos" | "star" | "mr" | "models";

const TABS: { id: LabTab; label: string; icon: typeof Activity }[] = [
  { id: "overview", label: "Overview", icon: Activity },
  { id: "eos", label: "Equation of State", icon: Layers },
  { id: "star", label: "Stellar Structure", icon: Orbit },
  { id: "mr", label: "Mass–Radius", icon: Gauge },
  { id: "models", label: "Model Explorer", icon: Database },
];

export default function LaboratoryPage() {
  const [activeTab, setActiveTab] = useState<LabTab>("overview");
  const [experiments, setExperiments] = useState<ExperimentSummary[]>([]);
  const [experimentId, setExperimentId] = useState<string>("polytrope-k5");
  const [checkpoint, setCheckpoint] = useState<CheckpointName>("best.pt");
  const [member, setMember] = useState<string>("ensemble_median");
  const [logEpsC, setLogEpsC] = useState<number>(Math.log10(580));
  const [debouncedEpsC, setDebouncedEpsC] = useState<number>(580);

  const [detail, setDetail] = useState<ExperimentDetail | null>(null);
  const [eosData, setEosData] = useState<EosResponse | null>(null);
  const [starData, setStarData] = useState<StarProfileResponse | null>(null);
  const [mrData, setMrData] = useState<MassRadiusResponse | null>(null);

  const [loadingRun, setLoadingRun] = useState<boolean>(true);
  const [loadingProfile, setLoadingProfile] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [registryEmpty, setRegistryEmpty] = useState<boolean>(false);
  const [retryTick, setRetryTick] = useState<number>(0);

  // Debounce central-density slider for smooth backend RK45/PINN updates
  useEffect(() => {
    const val = Math.round(Math.pow(10, logEpsC) * 10) / 10;
    const handle = setTimeout(() => setDebouncedEpsC(val), 140);
    return () => clearTimeout(handle);
  }, [logEpsC]);

  // 1. Load experiment registry once (and on manual retry)
  useEffect(() => {
    const ac = new AbortController();
    setError(null);
    fetchExperiments(ac.signal)
      .then((list) => {
        setExperiments(list);
        setRegistryEmpty(list.length === 0);
        if (list.length === 0) setLoadingRun(false);
        if (list.length > 0 && !list.some((e) => e.id === experimentId)) {
          setExperimentId(list[0].id);
        }
      })
      .catch((err) => {
        if (err.name !== "AbortError") {
          setError(
            IS_STATIC_MODE
              ? `Cannot load static BaryonX dataset (${err.message}). Run scripts/export_frontend_data.py or set NEXT_PUBLIC_DATA_MODE=api.`
              : `Cannot reach BaryonX FastAPI backend (${err.message}). Ensure uvicorn is running on port 8000 or NEXT_PUBLIC_API_URL is configured.`
          );
          setLoadingRun(false);
        }
      });
    return () => ac.abort();
  }, [retryTick]);

  // 2. Load experiment detail + M-R whenever experiment / checkpoint / member changes
  useEffect(() => {
    // Without any local run there is nothing to load; the empty-registry
    // banner explains which folders must exist.
    if (experiments.length === 0) return;
    // Runs are never aborted mid-flight: a superseded request that is cancelled
    // right after the detail response leaves the M-R payload stale. Stale results
    // are dropped with the flag instead, and the EoS payload is owned by effect 3.
    let stale = false;
    setLoadingRun(true);
    setError(null);

    (async () => {
      try {
        const det = await fetchExperimentDetail(experimentId, checkpoint);
        if (stale) return;
        setDetail(det);

        const validCheckpoints = det.available_checkpoints;
        if (validCheckpoints.length > 0 && !validCheckpoints.includes(checkpoint)) {
          setCheckpoint(det.default_checkpoint as CheckpointName);
          return;
        }

        const validMembers = det.is_ensemble ? ["ensemble_median", ...det.members] : det.members;
        const resolvedMember = validMembers.includes(member) ? member : validMembers[0];
        if (resolvedMember !== member) setMember(resolvedMember);

        // Clamp the slider to the experiment domain
        const clampedEps = Math.min(
          det.domain.eps_max_mev,
          Math.max(det.domain.eps_min_mev, debouncedEpsC)
        );
        if (Math.abs(clampedEps - debouncedEpsC) > 1.0) {
          setLogEpsC(Math.log10(det.domain.default_eps_c_mev));
        }

        const mr = await fetchMassRadius({
          experiment: experimentId,
          checkpoint,
          member: resolvedMember,
        });
        if (stale) return;
        setMrData(mr);
        setLoadingRun(false);
      } catch (err) {
        if (stale) return;
        setError(err instanceof Error ? err.message : "Request failed");
        setLoadingRun(false);
      }
    })();

    return () => {
      stale = true;
    };
  }, [experimentId, checkpoint, member, experiments.length, retryTick]);

  // 3. Load live star profile + EoS marker when central density slider moves
  useEffect(() => {
    if (!detail) return;
    // Same rule as effect 2: let the requests finish and drop stale answers.
    let stale = false;
    setLoadingProfile(true);
    const validMembers = detail.is_ensemble ? ["ensemble_median", ...detail.members] : detail.members;
    const resolvedMember = validMembers.includes(member) ? member : validMembers[0];

    const profileParams = {
      experiment: experimentId,
      checkpoint,
      member: resolvedMember,
      eps_c_mev: debouncedEpsC,
    };

    Promise.all([fetchStarProfile(profileParams), fetchEos(profileParams)])
      .then(([prof, eos]) => {
        if (stale) return;
        setStarData(prof);
        setEosData(eos);
        setLoadingProfile(false);
      })
      .catch((err) => {
        if (stale) return;
        setError(err instanceof Error ? err.message : "Request failed");
        setLoadingProfile(false);
      });

    return () => {
      stale = true;
    };
  }, [experimentId, checkpoint, member, debouncedEpsC, detail]);

  const epsDomain = detail?.domain ?? {
    eps_min_mev: 150,
    eps_max_mev: 2200,
    default_eps_c_mev: 580,
  };
  const currentEpsDisplay = Math.round(Math.pow(10, logEpsC) * 10) / 10;

  const memberOptions = useMemo(() => {
    if (!detail) return ["ensemble_median"];
    return detail.is_ensemble ? ["ensemble_median", ...detail.members] : detail.members;
  }, [detail]);

  return (
    <div className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6 lg:px-8">
      {/* Top Laboratory Header & Section Tabs */}
      <div className="mb-6 flex flex-col justify-between gap-4 border-b border-slate-800/80 pb-5 lg:flex-row lg:items-end">
        <div>
          <div className="flex items-center gap-2 font-mono text-[11px] uppercase tracking-[0.2em] text-cyanpulse">
            <span>BaryonX Scientific Laboratory</span>
            {detail && (
              <span className="rounded bg-slate-800/80 px-2 py-0.5 text-[10px] text-slate-300">
                {detail.n_members} ckpts · {detail.eos_mode}
              </span>
            )}
          </div>
          <h1 className="mt-1 font-display text-2xl font-semibold text-white sm:text-3xl">
            {detail?.name ?? "Loading Experiment..."}
          </h1>
        </div>

        {/* Section Tabs */}
        <div className="flex flex-wrap gap-1.5 rounded-xl border border-slate-800/90 bg-abyss/80 p-1">
          {TABS.map(({ id, label, icon: Icon }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setActiveTab(id)}
                className={`relative flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-medium transition ${
                  active ? "text-cyanbright" : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {active && (
                  <motion.span
                    layoutId="lab-tab-indicator"
                    transition={{ type: "spring", stiffness: 380, damping: 32 }}
                    className="absolute inset-0 rounded-lg border border-cyanpulse/35 bg-cyanpulse/12"
                  />
                )}
                <Icon className="relative z-10 h-3.5 w-3.5" />
                <span className="relative z-10">{label}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Mock NICER Warning Banner */}
      {detail?.is_mock_data && detail.mock_notice && (
        <div className="mb-6 flex items-start gap-3 rounded-xl border border-plasma/45 bg-plasma/10 px-4 py-3 text-xs text-amber-100">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-plasma" />
          <span>
            <strong className="font-mono uppercase text-plasma">Mock Data Notice: </strong>
            {detail.mock_notice}
          </span>
        </div>
      )}

      {/* Empty registry Banner */}
      {registryEmpty && (
        <div className="mb-6 rounded-xl border border-plasma/45 bg-plasma/10 p-4 font-mono text-xs text-amber-100">
          <strong>No pretrained runs found.</strong> The API only lists presets whose run folder and
          config file both exist, resolved from the project root. Expected paths:{" "}
          <code>results/synthetic_polytrope/ensemble</code>,{" "}
          <code>results/synthetic_piecewise/ensemble</code>,{" "}
          <code>results/nicer/ensemble</code> with <code>configs/*.yaml</code>. Start uvicorn from the
          project root so relative paths resolve.
        </div>
      )}

      {/* Error Banner */}
      {error && (
        <div className="mb-6 flex flex-wrap items-center gap-3 rounded-xl border border-crimsoncausal/50 bg-crimsoncausal/10 p-4 font-mono text-xs text-rose-200">
          <span className="flex-1">
            <strong>Backend Error:</strong> {error}
          </span>
          <button
            type="button"
            onClick={() => setRetryTick((t) => t + 1)}
            className="rounded-lg border border-crimsoncausal/60 bg-crimsoncausal/20 px-3 py-1.5 font-mono text-xs text-rose-100 hover:bg-crimsoncausal/30"
          >
            Retry
          </button>
        </div>
      )}

      {/* Main Split: Left Control Rail + Scientific Workspace */}
      <div className="grid gap-6 lg:grid-cols-12">
        {/* Left Control Rail */}
        <aside className="lg:col-span-3">
          <div className="lab-panel sticky top-20 space-y-5 rounded-2xl p-5">
            <div className="flex items-center justify-between border-b border-slate-800/80 pb-3">
              <div className="flex items-center gap-2 font-mono text-xs font-semibold uppercase tracking-wider text-slate-200">
                <Sliders className="h-3.5 w-3.5 text-cyanpulse" />
                Lab Controls
              </div>
              {(loadingRun || loadingProfile) && (
                <RefreshCw className="h-3.5 w-3.5 animate-spin text-cyanpulse" />
              )}
            </div>

            {/* Experiment selector */}
            <div>
              <label className="block font-mono text-[10px] uppercase tracking-wider text-slate-400">
                Pretrained Experiment
              </label>
              <select
                value={experimentId}
                onChange={(e) => setExperimentId(e.target.value)}
                className="mt-1.5 w-full rounded-lg border border-slate-700/80 bg-void/90 px-3 py-2 font-mono text-xs text-slate-100 focus:border-cyanpulse focus:outline-none"
              >
                {experiments.map((exp) => (
                  <option key={exp.id} value={exp.id}>
                    {exp.name}
                  </option>
                ))}
              </select>
            </div>

            {/* Checkpoint toggle */}
            <div>
              <label className="block font-mono text-[10px] uppercase tracking-wider text-slate-400">
                Checkpoint Artifact
              </label>
              <div className="mt-1.5 grid grid-cols-2 gap-2">
                {(["best.pt", "final.pt"] as CheckpointName[]).map((ck) => {
                  const available = (detail?.available_checkpoints ?? ["best.pt", "final.pt"]).includes(ck);
                  return (
                    <button
                      key={ck}
                      type="button"
                      disabled={!available}
                      title={available ? `Use ${ck}` : `${ck} is not present for this run`}
                      onClick={() => setCheckpoint(ck)}
                      className={`rounded-lg border px-3 py-2 font-mono text-xs transition disabled:cursor-not-allowed disabled:opacity-40 ${
                        checkpoint === ck
                          ? "border-cyanpulse/60 bg-cyanpulse/15 text-cyanbright"
                          : "border-slate-800 bg-void/70 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                      }`}
                    >
                      {ck}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Ensemble Member selector */}
            <div>
              <label className="block font-mono text-[10px] uppercase tracking-wider text-slate-400">
                Ensemble Member
              </label>
              <select
                value={member}
                onChange={(e) => setMember(e.target.value)}
                className="mt-1.5 w-full rounded-lg border border-slate-700/80 bg-void/90 px-3 py-2 font-mono text-xs text-slate-100 focus:border-cyanpulse focus:outline-none"
              >
                {memberOptions.map((m) => (
                  <option key={m} value={m}>
                    {m === "ensemble_median" ? "Ensemble Median (Representative)" : m}
                  </option>
                ))}
              </select>
            </div>

            {/* Central Energy Density Slider */}
            <div className="border-t border-slate-800/80 pt-4">
              <div className="flex items-baseline justify-between">
                <label className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
                  Central Density ε_c
                </label>
                <span className="font-mono text-xs font-semibold text-plasma">
                  {currentEpsDisplay.toFixed(1)} MeV/fm³
                </span>
              </div>
              <input
                type="range"
                className="sci-slider mt-3 w-full"
                min={Math.log10(epsDomain.eps_min_mev)}
                max={Math.log10(epsDomain.eps_max_mev)}
                step={0.01}
                value={logEpsC}
                onChange={(e) => setLogEpsC(parseFloat(e.target.value))}
              />
              <div className="mt-1.5 flex justify-between font-mono text-[10px] text-slate-500">
                <span>{epsDomain.eps_min_mev.toFixed(0)}</span>
                <span>log₁₀ ε_c = {logEpsC.toFixed(2)}</span>
                <span>{epsDomain.eps_max_mev.toFixed(0)}</span>
              </div>
            </div>

            {/* Live Compact Telemetry */}
            {detail && (
              <div className="space-y-2 rounded-xl border border-slate-800/80 bg-void/70 p-3 font-mono text-[11px]">
                <div className="text-[10px] uppercase tracking-wider text-slate-500">
                  Crust–Core Anchor
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">ε_anchor</span>
                  <span className="text-slate-200">{detail.anchor.eps_a_mev.toFixed(2)} MeV/fm³</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">ε_sat</span>
                  <span className="text-slate-200">{detail.anchor.eps_sat_mev.toFixed(1)} MeV/fm³</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">Precision</span>
                  <span className="text-cyanbright">float64</span>
                </div>
              </div>
            )}
          </div>
        </aside>

        {/* Main Workspace Canvas */}
        <section className="lg:col-span-9">
          {loadingRun && !eosData ? (
            <div className="lab-panel flex min-h-[420px] flex-col items-center justify-center rounded-2xl p-10 font-mono text-xs text-slate-400">
              <div className="h-9 w-9 animate-spin rounded-full border-2 border-cyanpulse/30 border-t-cyanpulse" />
              <p className="mt-4">Loading PyTorch float64 checkpoints &amp; computing RK45 validation...</p>
            </div>
          ) : (
            // Tab content swaps immediately: no exit animation gate, so the view still
            // changes when animations are paused (reduced motion, hidden tab).
            <div key={activeTab}>
                {activeTab === "overview" && eosData && starData && mrData && (
                  <div className="space-y-6">
                    {/* Overview Telemetry Grid */}
                    <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
                      <div className="lab-panel rounded-xl p-4">
                        <div className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
                          M_max (RK45 Validated)
                        </div>
                        <div className="mt-1.5 text-2xl font-semibold text-emeraldtruth">
                          <AnimatedNumber
                            value={mrData.summaries.rk45.m_max_msun}
                            decimals={3}
                            suffix=" M☉"
                          />
                        </div>
                      </div>
                      <div className="lab-panel rounded-xl p-4">
                        <div className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
                          R₁.₄ (RK45 Validated)
                        </div>
                        <div className="mt-1.5 text-2xl font-semibold text-cyanbright">
                          <AnimatedNumber
                            value={mrData.summaries.rk45.r_14_km}
                            decimals={2}
                            suffix=" km"
                          />
                        </div>
                      </div>
                      <div className="lab-panel rounded-xl p-4">
                        <div className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
                          Selected Star M (RK45)
                        </div>
                        <div className="mt-1.5 text-2xl font-semibold text-slate-100">
                          <AnimatedNumber
                            value={starData.rk45.total_mass_msun}
                            decimals={3}
                            suffix=" M☉"
                          />
                        </div>
                      </div>
                      <div className="lab-panel rounded-xl p-4">
                        <div className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
                          Sound Speed c_s²(ε_c)
                        </div>
                        <div className="mt-1.5 text-2xl font-semibold text-violetflux">
                          <AnimatedNumber value={eosData.selected_cs2} decimals={3} suffix=" c²" />
                        </div>
                      </div>
                    </div>

                    {/* Overview Quick Jump Panels */}
                    <div className="grid gap-5 md:grid-cols-2">
                      <div className="lab-panel rounded-2xl p-6">
                        <div className="font-mono text-[10px] uppercase tracking-wider text-cyanpulse">
                          Active Run Summary
                        </div>
                        <h3 className="mt-1 font-display text-lg font-semibold text-white">
                          {detail?.name}
                        </h3>
                        <p className="mt-2 text-xs leading-relaxed text-slate-400">
                          {detail?.description}
                        </p>
                        <div className="mt-5 flex flex-wrap gap-2">
                          <button
                            type="button"
                            onClick={() => setActiveTab("eos")}
                            className="rounded-lg border border-cyanpulse/40 bg-cyanpulse/15 px-3 py-1.5 font-mono text-xs text-cyanbright hover:bg-cyanpulse/25"
                          >
                            Inspect EoS →
                          </button>
                          <button
                            type="button"
                            onClick={() => setActiveTab("star")}
                            className="rounded-lg border border-slate-700 bg-obsidian px-3 py-1.5 font-mono text-xs text-slate-200 hover:border-cyanpulse/40"
                          >
                            3D Star Explorer →
                          </button>
                          <button
                            type="button"
                            onClick={() => setActiveTab("mr")}
                            className="rounded-lg border border-slate-700 bg-obsidian px-3 py-1.5 font-mono text-xs text-slate-200 hover:border-cyanpulse/40"
                          >
                            Mass–Radius Curve →
                          </button>
                        </div>
                      </div>

                      <div className="lab-panel rounded-2xl p-6">
                        <div className="font-mono text-[10px] uppercase tracking-wider text-emeraldtruth">
                          Current Star State (ε_c = {starData.eps_c_mev.toFixed(1)} MeV/fm³)
                        </div>
                        <div className="mt-4 space-y-2.5 font-mono text-xs">
                          <div className="flex justify-between border-b border-slate-800/70 pb-1.5">
                            <span className="text-slate-400">PINN Mass / RK45 Mass</span>
                            <span className="text-slate-100">
                              {starData.pinn.total_mass_msun.toFixed(3)} /{" "}
                              {starData.rk45.total_mass_msun.toFixed(3)} M☉
                            </span>
                          </div>
                          <div className="flex justify-between border-b border-slate-800/70 pb-1.5">
                            <span className="text-slate-400">PINN Radius / RK45 Radius</span>
                            <span className="text-slate-100">
                              {starData.pinn.radius_km.toFixed(2)} /{" "}
                              {starData.rk45.radius_km.toFixed(2)} km
                            </span>
                          </div>
                          <div className="flex justify-between border-b border-slate-800/70 pb-1.5">
                            <span className="text-slate-400">Central Pressure P(ε_c)</span>
                            <span className="text-cyanbright">
                              {eosData.selected_pressure_mev.toFixed(1)} MeV/fm³
                            </span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-slate-400">Compactness GM/(Rc²)</span>
                            <span className="text-violetflux">
                              {starData.rk45.compactness.toFixed(3)}
                            </span>
                          </div>
                        </div>
                      </div>
                    </div>

                    {/* Embed EoS preview directly on overview for immediate scientific richness */}
                    <EosExplorer eos={eosData} memberLabel={member} />
                  </div>
                )}

                {activeTab === "eos" && eosData && (
                  <EosExplorer eos={eosData} memberLabel={member} />
                )}

                {activeTab === "star" && starData && (
                  <StarExplorer profile={starData} epsDomain={epsDomain} />
                )}

                {activeTab === "mr" && mrData && <MassRadiusExplorer mr={mrData} />}

                {/* Missing-data state: a tab whose payload failed or is still empty */}
                {activeTab !== "models" &&
                  ((activeTab === "overview" && !(eosData && starData && mrData)) ||
                    (activeTab === "eos" && !eosData) ||
                    (activeTab === "star" && !starData) ||
                    (activeTab === "mr" && !mrData)) && (
                    <div className="lab-panel rounded-2xl p-8 text-center font-mono text-xs text-slate-400">
                      No data for this view. Check the backend error banner above, then confirm that
                      the run folder, config file and checkpoint exist under the project root.
                    </div>
                  )}

                {activeTab === "models" && (
                  <ModelExplorer
                    experiments={experiments}
                    selectedId={experimentId}
                    checkpoint={checkpoint}
                    detail={detail}
                    onSelectExperiment={(id) => {
                      setExperimentId(id);
                      setActiveTab("overview");
                    }}
                  />
                )}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
