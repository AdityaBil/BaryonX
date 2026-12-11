import type { Metadata } from "next";
import "katex/dist/katex.min.css";
import "./globals.css";
import { Navbar } from "@/components/Navbar";

// Fonts come from the local CSS font stacks in globals.css (no network fetch at
// build or run time) so the app works fully offline during local verification.

export const metadata: Metadata = {
  title: "BaryonX — Neutron-Star Equation of State PINN Laboratory",
  description:
    "Interactive astrophysics research laboratory for inverse inference of the neutron-star equation of state P(epsilon) via Tolman-Oppenheimer-Volkoff physics-informed neural networks.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark">
      <body className="font-sans text-slate-200 selection:bg-cyanpulse/30 selection:text-cyanbright">
        <Navbar />
        <main className="relative z-10">{children}</main>
      </body>
    </html>
  );
}
