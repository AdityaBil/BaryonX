"use client";

import dynamic from "next/dynamic";
import Link from "next/link";
import { useRef } from "react";
import { motion, useScroll, useTransform } from "framer-motion";
import {
  ArrowRight,
  Atom,
  BookOpen,
  Cpu,
  Gauge,
  GitBranch,
  Layers,
  Orbit,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { ParticleField } from "@/components/ParticleField";
import { MathBlock } from "@/components/MathBlock";

const NeutronStar3D = dynamic(
  () => import("@/components/NeutronStar3D").then((m) => m.NeutronStar3D),
  {
    ssr: false,
    loading: () => (
      <div className="flex h-[480px] w-full items-center justify-center rounded-2xl border border-slate-800/80 bg-abyss/70 lg:h-[580px]">
        <div className="flex flex-col items-center gap-3 font-mono text-xs text-slate-400">
          <div className="h-10 w-10 animate-spin rounded-full border-2 border-cyanpulse/30 border-t-cyanpulse" />
          Initializing WebGL Neutron Star...
        </div>
      </div>
    ),
  }
);

const PIPELINE_STEPS = [
  {
    step: "01",
    title: "Observational (M, R) Data",
    subtitle: "Synthetic Covariances & Mock NICER Posteriors",
    detail:
      "Correlated mass–radius measurements with Gaussian covariance ellipses or marginalized 2D KDE posterior densities.",
    accent: "from-cyanpulse/20 to-cyanpulse/5 border-cyanpulse/30 text-cyanbright",
  },
  {
    step: "02",
    title: "Dual-Network PINN",
    subtitle: "EoSNet + Hard-BC TOVStructureNet",
    detail:
      "Jointly learns P(ε) via causal Gauss–Legendre quadrature while satisfying m(0)=0 and P(R★)=P_surf identically.",
    accent: "from-violetflux/20 to-violetflux/5 border-violetflux/30 text-violetflux",
  },
  {
    step: "03",
    title: "EoS Reconstruction",
    subtitle: "P(ε), c_s²(ε/ε_sat) & K=5 UQ Bands",
    detail:
      "Recovers pressure and sound speed squared across supranuclear densities with 68% and 95% deep-ensemble credible bands.",
    accent: "from-plasma/20 to-plasma/5 border-plasma/30 text-plasma",
  },
  {
    step: "04",
    title: "Independent RK45 Validation",
    subtitle: "Authoritative Forward TOV Integration",
    detail:
      "Exports each inferred neural EoS to a monotone PCHIP TabulatedEoS (n=800) and integrates the TOV ODEs via SciPy RK45.",
    accent: "from-emeraldtruth/20 to-emeraldtruth/5 border-emeraldtruth/30 text-emeraldtruth",
  },
];

const CONCEPTS = [
  {
    icon: Orbit,
    title: "Neutron Stars",
    tex: "\\rho_c \\sim (2\\text{--}10)\\,\\rho_{\\mathrm{sat}}, \\quad R \\approx 11\\text{--}13\\text{ km}",
    body: "Collapsed stellar remnants packing 1.4–2.1 solar masses into a city-sized sphere where general relativity and dense nuclear physics intersect.",
  },
  {
    icon: Layers,
    title: "Equation of State P(ε)",
    tex: "P(\\epsilon) = P_a + \\int_{\\ln \\epsilon_a}^{\\ln \\epsilon} c_s^2(t)\\,e^t\\,dt",
    body: "Governs how cold, ultra-dense baryonic matter resists gravitational collapse. Parameterizing c_s² = σ(MLP) enforces 0 < c_s² < 1 by construction.",
  },
  {
    icon: Cpu,
    title: "Physics-Informed Neural Networks",
    tex: "\\mathcal{L} = w_{\\mathrm{tov}}\\mathcal{L}_{\\mathrm{TOV}} + w_{\\mathrm{data}}\\mathcal{L}_{\\mathrm{data}} + w_{\\mathrm{distill}}\\mathcal{L}_{\\mathrm{distill}}",
    body: "Embeds division-free relativistic TOV residuals, hard boundary conditions, and differentiable RK4 likelihood gradients directly into PyTorch float64 training.",
  },
  {
    icon: Atom,
    title: "TOV Equations",
    tex: "\\frac{dP}{dr} = -\\frac{(\\epsilon + P)(m + 4\\pi k r^3 P)}{r(r - 2m)}",
    body: "The Tolman–Oppenheimer–Volkoff hydrostatic equilibrium system in general relativity, mapping any microscopic EoS uniquely to a macroscopic M–R sequence.",
  },
  {
    icon: Gauge,
    title: "Mass–Radius Relationships",
    tex: "R_{1.4}, \\quad M_{\\max} = \\max_{\\epsilon_c} M(\\epsilon_c)",
    body: "Observable neutron-star masses and radii invert the TOV mapping, constraining stiffness around 1.4 M☉ and the maximum stable mass M_max.",
  },
  {
    icon: ShieldCheck,
    title: "Independent RK45 Verification",
    tex: "\\Delta_{\\mathrm{gap}} = \\langle\\delta M\\rangle + \\langle\\delta R\\rangle + \\langle\\delta P\\rangle",
    body: "Every neural EoS is validated forward with SciPy RK45 so headline physical accuracy never relies on the neural surrogate alone.",
  },
];

// Values are copied from the checked-in evaluation artifacts (best.pt):
//   results/synthetic_polytrope/eval_ensemble_best/metrics.json
//   results/synthetic_piecewise/eval_best/metrics.json
//   results/nicer/eval_best/metrics.json
// The Laboratory page reads either static exports (frontend/public/data/) or live FastAPI endpoints.
const VERIFIED_METRICS = [
  {
    label: "Polytrope K=5 RK45 R(M) Rel L2",
    value: "0.76%",
    sub: "member mean · median |ΔR₁.₄| = 0.097 km",
  },
  {
    label: "Causal Violation Rate",
    value: "0.000",
    sub: "0 < c_s² < 1 for every causal ensemble member",
  },
  {
    label: "Piecewise SLy K=5 |ΔR₁.₄|",
    value: "0.138 km",
    sub: "Forward-validated RK45 vs Read et al. SLy truth",
  },
  {
    label: "Surrogate Inference Speedup",
    value: "1,535×–3,445×",
    sub: "100-star M–R curve: 2.5–3.6 ms vs 5.6–8.5 s SciPy RK45",
  },
];

export default function HomePage() {
  const heroRef = useRef<HTMLDivElement | null>(null);
  const { scrollYProgress } = useScroll({
    target: heroRef,
    offset: ["start start", "end start"],
  });
  const starY = useTransform(scrollYProgress, [0, 1], [0, 72]);
  const starOpacity = useTransform(scrollYProgress, [0, 0.9], [1, 0.35]);

  return (
    <div className="relative overflow-hidden">
      <ParticleField density={56} />

      {/* HERO SECTION */}
      <section
        ref={heroRef}
        className="sci-grid relative mx-auto max-w-7xl px-4 pb-20 pt-10 sm:px-6 lg:px-8 lg:pb-28 lg:pt-16"
      >
        <div className="grid items-center gap-10 lg:grid-cols-12">
          {/* Left editorial column */}
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.65, ease: [0.22, 1, 0.36, 1] }}
            className="lg:col-span-6"
          >
            <div className="mb-5 inline-flex items-center gap-2 rounded-full border border-cyanpulse/30 bg-cyanpulse/10 px-3.5 py-1 font-mono text-[11px] uppercase tracking-[0.18em] text-cyanbright">
              <Sparkles className="h-3.5 w-3.5" />
              Relativistic Astrophysics · Float64 PINN Engine
            </div>

            <h1 className="font-display text-4xl font-semibold tracking-tight text-white sm:text-5xl lg:text-6xl lg:leading-[1.06]">
              Decoding the Physics of{" "}
              <span className="bg-gradient-to-r from-cyanbright via-cyanpulse to-violetflux bg-clip-text text-transparent">
                Neutron Stars.
              </span>
            </h1>

            <p className="mt-6 max-w-xl text-base leading-relaxed text-slate-300 sm:text-lg">
              Physics-informed neural networks for inverse inference of the neutron-star equation of
              state through relativistic stellar structure — coupling hard causal sound-speed
              quadrature, exact boundary conditions, and independent SciPy RK45 validation.
            </p>

            {/* Primary & secondary CTAs */}
            <div className="mt-8 flex flex-wrap items-center gap-4">
              <Link
                href="/lab"
                className="group inline-flex items-center gap-2.5 rounded-xl bg-gradient-to-r from-cyanpulse to-violetflux px-6 py-3.5 text-sm font-semibold text-void shadow-[0_0_32px_-8px_rgba(34,211,238,0.75)] transition hover:brightness-110"
              >
                Explore the Laboratory
                <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-1" />
              </Link>
              <Link
                href="/methodology"
                className="inline-flex items-center gap-2 rounded-xl border border-slate-700/80 bg-obsidian/80 px-5 py-3.5 text-sm font-medium text-slate-200 transition hover:border-cyanpulse/50 hover:text-cyanbright"
              >
                <BookOpen className="h-4 w-4" />
                Understand the Science
              </Link>
            </div>

            {/* Coordinate telemetry strip */}
            <div className="mt-10 grid grid-cols-3 gap-3 border-t border-slate-800/80 pt-6 font-mono text-xs">
              <div>
                <div className="text-[10px] uppercase tracking-wider text-slate-500">Precision</div>
                <div className="mt-0.5 text-slate-200">PyTorch float64</div>
              </div>
              <div>
                <div className="text-[10px] uppercase tracking-wider text-slate-500">Ensembles</div>
                <div className="mt-0.5 text-cyanbright">5 Pretrained Runs</div>
              </div>
              <div>
                <div className="text-[10px] uppercase tracking-wider text-slate-500">Validation</div>
                <div className="mt-0.5 text-emeraldtruth">SciPy RK45 (rtol=10⁻¹⁰)</div>
              </div>
            </div>
          </motion.div>

          {/* Right interactive 3D Neutron Star */}
          <motion.div
            style={{ y: starY, opacity: starOpacity }}
            initial={{ opacity: 0, scale: 0.96 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.85, ease: [0.22, 1, 0.36, 1] }}
            className="lg:col-span-6"
          >
            <NeutronStar3D densityNorm={0.48} starScale={1.0} />
          </motion.div>
        </div>
      </section>

      {/* SCIENTIFIC INFERENCE FLOW DIAGRAM */}
      <section className="relative mx-auto max-w-7xl px-4 py-16 sm:px-6 lg:px-8">
        <div className="mb-10 max-w-2xl">
          <div className="font-mono text-xs uppercase tracking-[0.2em] text-cyanpulse">
            Inverse Problem Architecture
          </div>
          <h2 className="mt-2 font-display text-2xl font-semibold text-white sm:text-3xl">
            From Observable Mass–Radius Data to Supranuclear Matter
          </h2>
          <p className="mt-3 text-sm leading-relaxed text-slate-400">
            How can we reconstruct the equation of state of extremely dense nuclear matter from
            macroscopic neutron-star observations? BaryonX couples neural EoS discovery directly
            with general-relativistic stellar structure.
          </p>
        </div>

        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
          {PIPELINE_STEPS.map((item, idx) => (
            <motion.div
              key={item.step}
              initial={{ opacity: 0, y: 24 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true, amount: 0.25 }}
              transition={{ duration: 0.5, delay: idx * 0.08 }}
              className="lab-panel group relative flex flex-col justify-between rounded-2xl p-5 transition hover:border-cyanpulse/35"
            >
              <div>
                <div className="flex items-center justify-between">
                  <span
                    className={`rounded-lg border bg-gradient-to-br px-2.5 py-1 font-mono text-xs font-semibold ${item.accent}`}
                  >
                    {item.step}
                  </span>
                  {idx < PIPELINE_STEPS.length - 1 && (
                    <ArrowRight className="hidden h-4 w-4 text-slate-600 transition group-hover:translate-x-1 group-hover:text-cyanpulse lg:block" />
                  )}
                </div>
                <h3 className="mt-4 font-display text-lg font-semibold text-white">{item.title}</h3>
                <p className="mt-1 font-mono text-[11px] text-cyanpulse/90">{item.subtitle}</p>
                <p className="mt-3 text-xs leading-relaxed text-slate-400">{item.detail}</p>
              </div>
            </motion.div>
          ))}
        </div>
      </section>

      {/* KEY SCIENTIFIC CONCEPTS */}
      <section className="relative mx-auto max-w-7xl px-4 py-16 sm:px-6 lg:px-8">
        <div className="mb-10 flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
          <div className="max-w-2xl">
            <div className="font-mono text-xs uppercase tracking-[0.2em] text-violetflux">
              Physical Foundations
            </div>
            <h2 className="mt-2 font-display text-2xl font-semibold text-white sm:text-3xl">
              Relativistic Structure Meets Differentiable Physics
            </h2>
          </div>
          <Link
            href="/methodology"
            className="inline-flex items-center gap-1.5 font-mono text-xs text-cyanbright hover:underline"
          >
            Read full mathematical formulation <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>

        <div className="grid gap-5 md:grid-cols-2 lg:grid-cols-3">
          {CONCEPTS.map(({ icon: Icon, title, tex, body }, idx) => (
            <motion.div
              key={title}
              initial={{ opacity: 0, y: 20 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true, amount: 0.2 }}
              transition={{ duration: 0.45, delay: idx * 0.06 }}
              className="lab-panel rounded-2xl p-6"
            >
              <div className="flex items-center gap-3">
                <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-slate-700/80 bg-obsidian text-cyanpulse">
                  <Icon className="h-4 w-4" />
                </div>
                <h3 className="font-display text-base font-semibold text-white">{title}</h3>
              </div>
              <MathBlock tex={tex} display className="mt-4 text-xs" />
              <p className="mt-3 text-xs leading-relaxed text-slate-400">{body}</p>
            </motion.div>
          ))}
        </div>
      </section>

      {/* VERIFIED PROJECT HIGHLIGHTS */}
      <section className="relative mx-auto max-w-7xl px-4 pb-24 pt-12 sm:px-6 lg:px-8">
        <div className="lab-panel lab-panel-accent rounded-3xl p-8 sm:p-10">
          <div className="flex flex-col justify-between gap-6 lg:flex-row lg:items-end">
            <div>
              <div className="inline-flex items-center gap-2 font-mono text-xs uppercase tracking-[0.18em] text-emeraldtruth">
                <GitBranch className="h-3.5 w-3.5" />
                Verified Repository Benchmarks (results/*/metrics.json, best.pt)
              </div>
              <h2 className="mt-2 font-display text-2xl font-semibold text-white sm:text-3xl">
                Measured Scientific Performance
              </h2>
              <p className="mt-2 max-w-2xl text-xs leading-relaxed text-slate-400">
                All headline figures are forward-validated by integrating each inferred neural EoS
                through SciPy RK45 rather than relying on the neural surrogate alone. NICER runs use
                synthetic mock posteriors for pipeline verification only.
              </p>
            </div>
            <Link
              href="/lab"
              className="inline-flex shrink-0 items-center gap-2 rounded-xl border border-cyanpulse/40 bg-cyanpulse/15 px-5 py-3 font-mono text-xs font-semibold text-cyanbright transition hover:bg-cyanpulse/25"
            >
              Inspect Live Checkpoints <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>

          <div className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {VERIFIED_METRICS.map((m) => (
              <div
                key={m.label}
                className="rounded-xl border border-slate-800/80 bg-void/70 p-4"
              >
                <div className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
                  {m.label}
                </div>
                <div className="mt-2 font-mono text-2xl font-semibold text-cyanbright">
                  {m.value}
                </div>
                <div className="mt-1.5 text-[11px] leading-snug text-slate-400">{m.sub}</div>
              </div>
            ))}
          </div>
        </div>
      </section>
    </div>
  );
}
