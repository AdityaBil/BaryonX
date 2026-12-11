import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        void: "#04060d",
        abyss: "#070b16",
        obsidian: "#0b1121",
        slatepanel: "#10182b",
        cyanpulse: "#22d3ee",
        cyanbright: "#67e8f9",
        violetflux: "#818cf8",
        plasma: "#f59e0b",
        emeraldtruth: "#10b981",
        crimsoncausal: "#f43f5e",
      },
      fontFamily: {
        sans: ["var(--font-inter)", "system-ui", "sans-serif"],
        display: ["var(--font-space-grotesk)", "system-ui", "sans-serif"],
        mono: ["var(--font-jetbrains-mono)", "ui-monospace", "monospace"],
      },
      backgroundImage: {
        "cosmic-radial":
          "radial-gradient(ellipse 80% 60% at 50% 0%, rgba(34,211,238,0.09), transparent 65%), radial-gradient(ellipse 60% 50% at 85% 25%, rgba(129,140,248,0.08), transparent 60%)",
      },
    },
  },
  plugins: [],
};

export default config;
