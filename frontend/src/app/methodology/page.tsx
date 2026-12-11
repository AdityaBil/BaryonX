"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import { ArrowRight, AlertTriangle, Github, FlaskConical } from "lucide-react";
import { MathBlock } from "@/components/MathBlock";

export default function MethodologyPage() {
  return (
    <div className="mx-auto max-w-4xl px-4 py-12 sm:px-6 lg:px-8">
      {/* Paper header */}
      <motion.div
        initial={{ opacity: 0, y: 16 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5 }}
        className="border-b border-slate-800/80 pb-8"
      >
        <div className="font-mono text-xs uppercase tracking-[0.2em] text-cyanpulse">
          Scientific Methodology &amp; Formulation
        </div>
        <h1 className="mt-3 font-display text-3xl font-semibold tracking-tight text-white sm:text-4xl">
          Inverse Neutron-Star Equation of State Inference via Relativistic PINNs
        </h1>
        <p className="mt-4 text-sm leading-relaxed text-slate-300">
          BaryonX reconstructs the dense-matter equation of state{" "}
          <MathBlock tex="P(\epsilon)" /> from macroscopic mass–radius observations{" "}
          <MathBlock tex="(M, R)" /> by coupling a physically constrained neural EoS network with a
          hard-boundary Tolman–Oppenheimer–Volkoff structure network and an independent SciPy RK45
          forward-validation pipeline.
        </p>
        <div className="mt-6 flex flex-wrap gap-3">
          <Link
            href="/lab"
            className="inline-flex items-center gap-2 rounded-lg bg-cyanpulse/15 px-4 py-2 font-mono text-xs font-medium text-cyanbright ring-1 ring-cyanpulse/40 transition hover:bg-cyanpulse/25"
          >
            <FlaskConical className="h-3.5 w-3.5" />
            Open Interactive Laboratory
          </Link>
          <a
            href="https://github.com/AdityaBil/BaryonX"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-2 rounded-lg border border-slate-800 bg-obsidian px-4 py-2 font-mono text-xs text-slate-300 transition hover:border-slate-700 hover:text-white"
          >
            <Github className="h-3.5 w-3.5" />
            Source Repository (AdityaBil/BaryonX)
          </a>
        </div>
      </motion.div>

      <article className="mt-10 space-y-12 text-sm leading-relaxed text-slate-300">
        {/* 1. Units & TOV */}
        <section>
          <h2 className="font-display text-xl font-semibold text-white">
            1. Dimensionless Natural Units &amp; The TOV System
          </h2>
          <p className="mt-3">
            Setting <MathBlock tex="G = c = 1" />, <MathBlock tex="M_0 = M_\odot" />, length scale{" "}
            <MathBlock tex="R_0 = G M_\odot / c^2 = 1.4766\text{ km}" />, and energy-density scale{" "}
            <MathBlock tex="\epsilon_{\mathrm{unit}} = 100\text{ MeV/fm}^3" /> yields a single
            dimensionless coupling{" "}
            <MathBlock tex="k = G \epsilon_{\mathrm{unit}} R_0^2 / c^4 \approx 2.887 \times 10^{-4}" />
            , with nuclear saturation density{" "}
            <MathBlock tex="\epsilon_{\mathrm{sat}} \approx 1.515\,(151.5\text{ MeV/fm}^3)" />.
            Hydrostatic equilibrium in general relativity obeys the Tolman–Oppenheimer–Volkoff
            equations:
          </p>
          <MathBlock
            display
            tex="\frac{dm}{dr} = 4\pi k r^2 \epsilon(P), \qquad \frac{dP}{dr} = -\frac{(\epsilon + P)(m + 4\pi k r^3 P)}{r(r - 2m)}."
          />
          <p className="mt-3 text-slate-400">
            Because pressure spans ~14 orders of magnitude from the outer crust (
            <MathBlock tex="\rho_{\mathrm{surf}} = 10^5\text{ g/cm}^3" />) to the core, all model
            checkpoints and ODE integrations strictly require <code className="text-cyanbright">float64</code>{" "}
            precision.
          </p>
        </section>

        {/* 2. Hard-BC Structure Net */}
        <section>
          <h2 className="font-display text-xl font-semibold text-white">
            2. Hard-BC Structure Network (TOVStructureNet) &amp; Division-Free Residuals
          </h2>
          <p className="mt-3">
            In the free-boundary radial coordinate{" "}
            <MathBlock tex="\tilde{r} = r / R_\star \in [0, 1]" /> and log central density{" "}
            <MathBlock tex="s = \ln \epsilon_c" />, <code className="text-cyanbright">TOVStructureNet</code>{" "}
            enforces the center regularity and surface pressure boundary conditions identically by
            construction:
          </p>
          <MathBlock
            display
            tex="m(\tilde{r}) = (R_\star \tilde{r})^3 \mu(\tilde{r}), \qquad \mu(\tilde{r}) = \frac{4\pi k}{3}\epsilon_c \exp\!\big(-\tilde{r}^2\,\mathrm{softplus}(z_m(\tilde{r}, s))\big)"
          />
          <MathBlock
            display
            tex="\ln P(\tilde{r}) = \ln P_c + L\,\tilde{r}^2 \exp\!\big(h(\tilde{r}, s) - h(1, s)\big), \qquad L = \ln(P_{\mathrm{surf}}/P_c) < 0"
          />
          <MathBlock
            display
            tex="R_\star(s) = R_{\min} + (R_{\max} - R_{\min})\,\sigma(z_R(s))"
          />
          <p className="mt-3">
            Factoring <MathBlock tex="m = r^3 \mu" /> cancels the <MathBlock tex="0/0" />{" "}
            coordinate singularity at <MathBlock tex="r = 0" />, producing normalized division-free
            residuals:
          </p>
          <MathBlock
            display
            tex="r_m = \frac{3\mu + \tilde{r}\,\partial_{\tilde{r}}\mu - 4\pi k \epsilon(P)}{3\mu + 4\pi k \epsilon(P)}, \qquad r_P = \frac{\partial_{\tilde{r}}\ln P - f}{1 + |f|}"
          />
          <p className="mt-3 text-slate-400">
            All production configs enable <code className="text-cyanbright">residual_learning: true</code>
            , adding a precomputed 1D/2D cubic B-spline reference solution (
            <MathBlock tex="\Gamma_{\mathrm{ref}} = 2.5" />) so training starts near a physical
            equilibrium star.
          </p>
        </section>

        {/* 3. Causal EoSNet */}
        <section>
          <h2 className="font-display text-xl font-semibold text-white">
            3. Causal Sound-Speed Parameterization (EoSNet)
          </h2>
          <p className="mt-3">
            Below the crust–core anchor <MathBlock tex="\rho_{\mathrm{anchor}} = 10^{14}\text{ g/cm}^3" />{" "}
            (<MathBlock tex="\epsilon_a \approx 57.15\text{ MeV/fm}^3" />), the EoS follows the fixed
            4-piece Read et al. (2009) SLy crust. Above <MathBlock tex="x_a = \ln \epsilon_a" />:
          </p>
          <ul className="mt-3 list-disc space-y-2 pl-5 text-slate-300">
            <li>
              <strong className="text-cyanbright">Causal mode (default):</strong> predicts{" "}
              <MathBlock tex="c_s^2(x) = \sigma(\mathrm{MLP}(x))" /> and integrates pressure via
              12-point Gauss–Legendre quadrature, guaranteeing{" "}
              <MathBlock tex="0 < c_s^2 < 1" /> and <MathBlock tex="dP/d\epsilon > 0" /> everywhere
              by construction.
            </li>
            <li>
              <strong className="text-plasma">Direct mode (T6 ablation):</strong> predicts{" "}
              <MathBlock tex="\ln P(x)" /> directly with a soft penalty on causality violations,
              which can still become superluminal (<MathBlock tex="c_s^2 > 1" />) at high density.
            </li>
          </ul>
          <MathBlock
            display
            tex="P(\epsilon) = P_a + \int_{x_a}^{\ln\epsilon} \sigma(\mathrm{MLP}(t))\,e^t\,dt"
          />
        </section>

        {/* 4. Three-Stage Training & UQ */}
        <section>
          <h2 className="font-display text-xl font-semibold text-white">
            4. Differentiable RK4 Likelihood, Three-Stage Training &amp; Ensemble UQ
          </h2>
          <p className="mt-3">
            To pass clean observational <MathBlock tex="(M, R)" /> gradients directly into{" "}
            <code className="text-cyanbright">EoSNet</code>, BaryonX integrates the TOV system in the
            singularity-free enthalpy-like variable{" "}
            <MathBlock tex="u = \sqrt{\ln(P_c / P)}" /> using 150 differentiable RK4 steps during
            joint training:
          </p>
          <ol className="mt-3 list-decimal space-y-2 pl-5 text-slate-300">
            <li>
              <strong>Physics warm-up:</strong> 500 AdamW + 150 L-BFGS steps on{" "}
              <code>TOVStructureNet</code> with <code>EoSNet</code> frozen.
            </li>
            <li>
              <strong>Joint AdamW (600 steps):</strong> surface-clustered Sobol collocation points +
              Residual-based Adaptive Refinement (RAR), inverse-gradient loss balancing, RK4 data
              NLL, and stop-gradient RK4 profile distillation.
            </li>
            <li>
              <strong>Structure L-BFGS (200 iters):</strong> freezes <code>EoSNet</code> and refines{" "}
              <code>TOVStructureNet</code>, saving <code>best.pt</code> whenever the label-free{" "}
              <code>consistency_gap</code> reaches a minimum.
            </li>
          </ol>
          <p className="mt-3 text-slate-400">
            Uncertainty bands (median, 68%, and 95% quantiles) are computed across independently
            seeded <MathBlock tex="K = 5" /> deep ensembles.
          </p>
        </section>

        {/* 5. Honest Limitations */}
        <section className="rounded-2xl border border-plasma/35 bg-plasma/5 p-6">
          <div className="flex items-center gap-2 font-mono text-xs uppercase tracking-wider text-plasma">
            <AlertTriangle className="h-4 w-4" />
            Scientific Integrity &amp; Honest Limitations
          </div>
          <ul className="mt-4 list-disc space-y-2 pl-5 text-xs leading-relaxed text-slate-300">
            <li>
              <strong>Mock NICER Posteriors:</strong> The bundled NICER run uses synthetic
              two-piece-normal mock posteriors reconstructed from approximate published 68%
              intervals (Riley et al. 2019/2021; Choudhury et al. 2024), not real Zenodo posterior
              files. It validates pipeline mechanics only.
            </li>
            <li>
              <strong>Deep-Ensemble 95% Under-Calibration:</strong> Single-architecture SiLU deep
              ensembles trained on one fixed catalog collapse into a narrow EoS basin and
              underestimate epistemic uncertainty (95% coverage 0.06–0.15 vs 0.90 target).
            </li>
            <li>
              <strong>Forward RK45 Validation is Authoritative:</strong> Because interior PINN
              profiles exhibit a 7%–17% consistency gap (largest in low-mass outer crusts), every
              headline metric and M–R validation curve is independently computed via SciPy RK45 on
              the exported PCHIP EoS table.
            </li>
          </ul>
        </section>

        <div className="flex justify-end pt-2">
          <Link
            href="/lab"
            className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyanpulse to-violetflux px-5 py-3 text-xs font-semibold text-void"
          >
            Enter the Scientific Laboratory <ArrowRight className="h-4 w-4" />
          </Link>
        </div>
      </article>
    </div>
  );
}
