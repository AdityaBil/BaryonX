import type {
  CheckpointName,
  EosResponse,
  ExperimentDetail,
  ExperimentSummary,
  HealthResponse,
  MassRadiusResponse,
  MetricsResponse,
  StarProfileResponse,
} from "./types";

const API_BASE = process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "";
const DATA_MODE = process.env.NEXT_PUBLIC_DATA_MODE || (API_BASE ? "api" : "static");
const STATIC_MODE = DATA_MODE !== "api";
export const IS_STATIC_MODE = STATIC_MODE;

type StaticProfileEntry = { eps_c_mev: number; data: StarProfileResponse };
type StaticRun = {
  detail: ExperimentDetail;
  eos: Record<string, EosResponse>;
  mass_radius: Record<string, MassRadiusResponse>;
  profiles: Record<string, StaticProfileEntry[]>;
  metrics: MetricsResponse;
};

type StaticManifest = { mode: "static"; experiments: ExperimentSummary[] };

const staticRunCache = new Map<string, Promise<StaticRun>>();
let staticManifest: Promise<StaticManifest> | null = null;

function fetchStaticManifest(signal?: AbortSignal): Promise<StaticManifest> {
  if (!staticManifest) {
    staticManifest = fetch("/data/manifest.json", {
      signal,
      headers: { Accept: "application/json" },
    }).then(async (res) => {
      if (!res.ok) throw new Error(`Static data manifest failed (${res.status})`);
      return (await res.json()) as StaticManifest;
    });
  }
  return staticManifest;
}

function fetchStaticRun(id: string, signal?: AbortSignal): Promise<StaticRun> {
  const cached = staticRunCache.get(id);
  if (cached) return cached;
  const request = fetch(`/data/runs/${encodeURIComponent(id)}/best.json`, {
    signal,
    headers: { Accept: "application/json" },
  }).then(async (res) => {
    if (!res.ok) throw new Error(`Static data for ${id} failed (${res.status})`);
    return (await res.json()) as StaticRun;
  });
  staticRunCache.set(id, request);
  return request;
}

function selectedMember(run: StaticRun, member?: string): string {
  if (member && run.eos[member]) return member;
  return run.detail.is_ensemble ? "ensemble_median" : run.detail.members[0];
}

function interpolate(x: number[], y: (number | null)[], target: number): number {
  const points = x
    .map((value, index) => ({ x: value, y: y[index] }))
    .filter((point): point is { x: number; y: number } => point.y !== null && Number.isFinite(point.y));
  if (!points.length) return Number.NaN;
  if (target <= points[0].x) return points[0].y;
  if (target >= points[points.length - 1].x) return points[points.length - 1].y;
  for (let i = 1; i < points.length; i += 1) {
    if (target <= points[i].x) {
      const a = points[i - 1];
      const b = points[i];
      const t = (target - a.x) / (b.x - a.x || 1);
      return a.y + t * (b.y - a.y);
    }
  }
  return points[points.length - 1].y;
}

async function fetchJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const url = `${API_BASE}${path}`;
  const res = await fetch(url, {
    signal,
    headers: { Accept: "application/json" },
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      if (Array.isArray(err?.detail)) {
        // FastAPI validation errors are a list of {loc, msg} objects.
        detail = err.detail
          .map((item: any) => `${Array.isArray(item?.loc) ? item.loc.join(".") + ": " : ""}${item?.msg ?? "invalid value"}`)
          .join("; ");
      } else if (err?.detail) {
        detail = String(err.detail);
      }
    } catch {
      // ignore parse failure
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  if (STATIC_MODE) {
    return fetchStaticManifest(signal).then((manifest) => ({
      status: "ok",
      dtype: "static-export",
      torch_version: "offline",
      available_experiments: manifest.experiments.length,
      cached_runs: staticRunCache.size,
    }));
  }
  return fetchJson<HealthResponse>("/api/health", signal);
}

export function fetchExperiments(signal?: AbortSignal): Promise<ExperimentSummary[]> {
  if (STATIC_MODE) return fetchStaticManifest(signal).then((manifest) => manifest.experiments);
  return fetchJson<ExperimentSummary[]>("/api/experiments", signal);
}

export function fetchExperimentDetail(
  id: string,
  checkpoint: CheckpointName,
  signal?: AbortSignal
): Promise<ExperimentDetail> {
  if (STATIC_MODE) return fetchStaticRun(id, signal).then((run) => run.detail);
  const q = new URLSearchParams({ checkpoint });
  return fetchJson<ExperimentDetail>(`/api/experiments/${encodeURIComponent(id)}?${q}`, signal);
}

export function fetchEos(
  params: {
    experiment: string;
    checkpoint: CheckpointName;
    member?: string;
    eps_c_mev?: number;
  },
  signal?: AbortSignal
): Promise<EosResponse> {
  if (STATIC_MODE) {
    return fetchStaticRun(params.experiment, signal).then((run) => {
      const key = selectedMember(run, params.member);
      const base = run.eos[key];
      const target = Math.min(
        run.detail.domain.eps_max_mev,
        Math.max(run.detail.domain.eps_min_mev, params.eps_c_mev ?? run.detail.domain.default_eps_c_mev)
      );
      const memberPressure = key === "ensemble_median" ? base.pressure_mev.med : base.member_pressure_mev ?? base.pressure_mev.med;
      const memberCs2 = key === "ensemble_median" ? base.cs2.med : base.member_cs2 ?? base.cs2.med;
      const targetOverSat = interpolate(base.eps_mev, base.eps_over_sat, target);
      return {
        ...base,
        checkpoint: "best.pt",
        selected_eps_c_mev: target,
        selected_eps_c_over_sat: targetOverSat,
        selected_pressure_mev: interpolate(base.eps_mev, memberPressure, target),
        selected_cs2: interpolate(base.eps_over_sat, memberCs2, targetOverSat),
      };
    });
  }
  const q = new URLSearchParams({
    experiment: params.experiment,
    checkpoint: params.checkpoint,
  });
  if (params.member) q.set("member", params.member);
  if (params.eps_c_mev !== undefined) q.set("eps_c_mev", params.eps_c_mev.toFixed(1));
  return fetchJson<EosResponse>(`/api/eos?${q}`, signal);
}

export function fetchStarProfile(
  params: {
    experiment: string;
    checkpoint: CheckpointName;
    member?: string;
    eps_c_mev: number;
  },
  signal?: AbortSignal
): Promise<StarProfileResponse> {
  if (STATIC_MODE) {
    return fetchStaticRun(params.experiment, signal).then((run) => {
      const key = selectedMember(run, params.member);
      const entries = run.profiles[key] ?? [];
      if (!entries.length) throw new Error(`No static profile data for ${params.experiment}`);
      return entries.reduce((best, current) =>
        Math.abs(current.eps_c_mev - params.eps_c_mev) < Math.abs(best.eps_c_mev - params.eps_c_mev)
          ? current
          : best
      ).data;
    });
  }
  const q = new URLSearchParams({
    experiment: params.experiment,
    checkpoint: params.checkpoint,
    eps_c_mev: params.eps_c_mev.toFixed(1),
  });
  if (params.member) q.set("member", params.member);
  return fetchJson<StarProfileResponse>(`/api/star/profile?${q}`, signal);
}

export function fetchMassRadius(
  params: {
    experiment: string;
    checkpoint: CheckpointName;
    member?: string;
  },
  signal?: AbortSignal
): Promise<MassRadiusResponse> {
  if (STATIC_MODE) {
    return fetchStaticRun(params.experiment, signal).then((run) => {
      const key = selectedMember(run, params.member);
      return run.mass_radius[key];
    });
  }
  const q = new URLSearchParams({
    experiment: params.experiment,
    checkpoint: params.checkpoint,
  });
  if (params.member) q.set("member", params.member);
  return fetchJson<MassRadiusResponse>(`/api/mass-radius?${q}`, signal);
}

export function fetchMetrics(
  experiment: string,
  checkpoint: CheckpointName,
  signal?: AbortSignal
): Promise<MetricsResponse> {
  if (STATIC_MODE) return fetchStaticRun(experiment, signal).then((run) => run.metrics);
  const q = new URLSearchParams({ experiment, checkpoint });
  return fetchJson<MetricsResponse>(`/api/metrics?${q}`, signal);
}
