"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { motion } from "framer-motion";
import { Atom, FlaskConical, BookOpen, Github, Menu, X } from "lucide-react";
import { useState } from "react";

const NAV_ITEMS = [
  { href: "/", label: "Overview", icon: Atom },
  { href: "/lab", label: "Laboratory", icon: FlaskConical },
  { href: "/methodology", label: "Methodology", icon: BookOpen },
];

export function Navbar() {
  const pathname = usePathname();
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <header className="sticky top-0 z-50 border-b border-slate-800/70 bg-void/80 backdrop-blur-xl">
      <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-4 sm:px-6 lg:px-8">
        <Link href="/" className="group flex items-center gap-3">
          <div className="relative flex h-9 w-9 items-center justify-center rounded-lg border border-cyanpulse/30 bg-obsidian shadow-[0_0_24px_-6px_rgba(34,211,238,0.45)] transition-colors group-hover:border-cyanpulse/60">
            <span className="h-2.5 w-2.5 rounded-full bg-cyanbright shadow-[0_0_12px_rgba(103,232,249,0.9)]" />
            <span className="absolute inset-1 rounded-full border border-violetflux/40 animate-[spin_10s_linear_infinite]" />
          </div>
          <div className="leading-tight">
            <span className="font-display text-base font-semibold tracking-tight text-slate-100">
              Baryon<span className="text-cyanpulse">X</span>
            </span>
            <p className="font-mono text-[10px] uppercase tracking-[0.18em] text-slate-400">
              Neutron-Star PINN Lab
            </p>
          </div>
        </Link>

        {/* Desktop nav */}
        <nav className="hidden items-center gap-1 rounded-full border border-slate-800/80 bg-abyss/80 p-1 md:flex">
          {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
            const active = href === "/" ? pathname === "/" : pathname.startsWith(href);
            return (
              <Link
                key={href}
                href={href}
                className={`relative flex items-center gap-2 rounded-full px-4 py-1.5 text-sm font-medium transition-colors ${
                  active ? "text-cyanbright" : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {active && (
                  <motion.span
                    layoutId="baryonx-nav-pill"
                    transition={{ type: "spring", stiffness: 360, damping: 32 }}
                    className="absolute inset-0 rounded-full border border-cyanpulse/35 bg-cyanpulse/10"
                  />
                )}
                <Icon className="relative z-10 h-3.5 w-3.5" />
                <span className="relative z-10">{label}</span>
              </Link>
            );
          })}
        </nav>

        {/* Right actions */}
        <div className="hidden items-center gap-3 md:flex">
          <a
            href="https://github.com/AdityaBil/BaryonX"
            target="_blank"
            rel="noopener noreferrer"
            className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-obsidian/80 px-3 py-1.5 font-mono text-xs text-slate-300 transition hover:border-slate-700 hover:text-white"
          >
            <Github className="h-3.5 w-3.5" />
            <span>GitHub</span>
          </a>
          <Link
            href="/lab"
            className="rounded-lg bg-gradient-to-r from-cyanpulse to-violetflux px-3.5 py-1.5 text-xs font-semibold text-void shadow-[0_0_24px_-6px_rgba(34,211,238,0.65)] transition hover:brightness-110"
          >
            Launch Lab
          </Link>
        </div>

        {/* Mobile menu toggle */}
        <button
          type="button"
          aria-label="Toggle navigation menu"
          onClick={() => setMobileOpen((v) => !v)}
          className="inline-flex items-center justify-center rounded-lg border border-slate-800 p-2 text-slate-300 md:hidden"
        >
          {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
        </button>
      </div>

      {mobileOpen && (
        <div className="border-t border-slate-800/80 bg-abyss/95 px-4 py-3 md:hidden">
          <div className="flex flex-col gap-1">
            {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
              const active = href === "/" ? pathname === "/" : pathname.startsWith(href);
              return (
                <Link
                  key={href}
                  href={href}
                  onClick={() => setMobileOpen(false)}
                  className={`flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium ${
                    active
                      ? "border border-cyanpulse/30 bg-cyanpulse/10 text-cyanbright"
                      : "text-slate-300 hover:bg-slate-900"
                  }`}
                >
                  <Icon className="h-4 w-4" />
                  {label}
                </Link>
              );
            })}
            <a
              href="https://github.com/AdityaBil/BaryonX"
              target="_blank"
              rel="noopener noreferrer"
              className="mt-1 flex items-center gap-2.5 rounded-lg px-3 py-2 font-mono text-xs text-slate-400 hover:bg-slate-900 hover:text-slate-200"
            >
              <Github className="h-4 w-4" />
              AdityaBil/BaryonX
            </a>
          </div>
        </div>
      )}
    </header>
  );
}
