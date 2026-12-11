export type ExperimentCategory = "synthetic" | "ablation" | "nicer_mock";
export type CheckpointName = "best.pt" | "final.pt";

export interface HealthResponse {
  status: "ok";
  dtype: string;
  torch_version: string;
  available_experiments: number;
  cached_runs: number;
}

export interface ExperimentSummary {
  id: string;
  name: string;
  short_label: string;
  category: ExperimentCategory;
  description: string;
  run_dir: string;
  config_path: string;
  default_checkpoint: CheckpointName;
  available_checkpoints: string[];
  n_members: number;
  members: string[];
  eos_mode: string;
  has_truth: boolean;
  is_mock_data: boolean;
  mock_notice: string | null;
  has_eval_metrics: boolean;
}

export interface ExperimentDetail extends ExperimentSummary {
  config: Record<string, unknown>;
  domain: {
    eps_min_mev: number;
    eps_max_mev: number;
    default_eps_c_mev: number;
  };
  anchor: {
    eps_a_mev: number;
    p_a_mev: number;
    cs2_a: number;
    eps_sat_mev: number;
  };
  representative_member: string;
  is_ensemble: boolean;
  metrics: Record<string, any> | null;
}

export interface BandSeries {
  med: (number | null)[];
  lo68: (number | null)[];
  hi68: (number | null)[];
  lo95: (number | null)[];
  hi95: (number | null)[];
}

export interface EosResponse {
  experiment_id: string;
  checkpoint: string;
  is_ensemble: boolean;
  is_mock_data: boolean;
  mock_notice: string | null;
  units: Record<string, string>;
  eps_mev: number[];
  eps_over_sat: number[];
  pressure_mev: BandSeries;
  cs2: BandSeries;
  member_pressure_mev: number[] | null;
  member_cs2: number[] | null;
  truth_pressure_mev: number[] | null;
  truth_cs2: number[] | null;
  selected_eps_c_mev: number;
  selected_eps_c_over_sat: number;
  selected_pressure_mev: number;
  selected_cs2: number;
  constants: {
    conformal_cs2: number;
    causal_cs2: number;
    eps_sat_mev: number;
  };
}

export interface ProfileSeries {
  r_km: number[];
  r_tilde: number[];
  mass_msun: number[];
  pressure_mev: number[];
  eps_mev: number[];
  radius_km: number;
  total_mass_msun: number;
  compactness: number;
}

export interface RelativeDiffSeries {
  r_tilde: number[];
  rel_diff_m: number[];
  rel_diff_p: number[];
  rel_diff_eps: number[];
}

export interface StarProfileResponse {
  experiment_id: string;
  checkpoint: string;
  member: string;
  member_label: string;
  eps_c_mev: number;
  eps_c_over_sat: number;
  units: Record<string, string>;
  pinn: ProfileSeries;
  rk45: ProfileSeries;
  relative_diff: RelativeDiffSeries;
  deltas: {
    delta_m_msun: number;
    delta_r_km: number;
    rel_err_m: number;
    rel_err_r: number;
  };
}

export interface CurvePointSeries {
  radius_km: number[];
  mass_msun: number[];
  eps_c_mev: number[];
}

export interface SyntheticObservation {
  mass_msun: number;
  radius_km: number;
  ellipse_1sigma_r: number[];
  ellipse_1sigma_m: number[];
  ellipse_2sigma_r: number[];
  ellipse_2sigma_m: number[];
}

export interface NicerContour {
  pulsar: string;
  r_grid: number[];
  m_grid: number[];
  z_grid: number[][];
  level_68: number;
  level_95: number;
  sample_r: number[];
  sample_m: number[];
}

export interface MassRadiusSummary {
  r_14_km: number | null;
  m_max_msun: number | null;
  r_at_m_max_km: number | null;
  eps_c_at_m_max_mev: number | null;
}

export interface MassRadiusResponse {
  experiment_id: string;
  checkpoint: string;
  member: string;
  is_ensemble: boolean;
  is_mock_data: boolean;
  mock_notice: string | null;
  units: Record<string, string>;
  m_grid_msun: number[];
  pinn_radius_band_km: BandSeries;
  pinn_member_curve: CurvePointSeries;
  rk45_curve: CurvePointSeries;
  truth_curve: CurvePointSeries | null;
  synthetic_observations: SyntheticObservation[] | null;
  nicer_contours: NicerContour[] | null;
  summaries: {
    pinn: MassRadiusSummary;
    rk45: MassRadiusSummary;
    truth?: MassRadiusSummary;
  };
  rk45_vs_truth_deltas: {
    delta_r_14_km: number;
    delta_m_max_msun: number;
  } | null;
}

export interface MetricsResponse {
  experiment_id: string;
  checkpoint: string;
  is_mock_data: boolean;
  mock_notice: string | null;
  eval_path: string | null;
  metrics: Record<string, any> | null;
}
