"use client";

import { useEffect, useRef } from "react";

interface PlotlyChartProps {
  data: Record<string, any>[];
  layout: Record<string, any>;
  config?: Record<string, any>;
  className?: string;
  height?: number;
}

export function PlotlyChart({
  data,
  layout,
  config,
  className = "",
  height = 380,
}: PlotlyChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let active = true;
    let plotlyModule: any = null;
    const node = containerRef.current;
    if (!node) return;

    const mergedLayout = {
      autosize: true,
      height,
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(7,11,22,0.55)",
      font: {
        family: "var(--font-jetbrains-mono), ui-monospace, monospace",
        size: 11,
        color: "#cbd5e1",
      },
      margin: { l: 62, r: 22, t: 36, b: 54 },
      hoverlabel: {
        bgcolor: "#0b1121",
        bordercolor: "rgba(34,211,238,0.45)",
        font: {
          family: "var(--font-jetbrains-mono), monospace",
          size: 11,
          color: "#f1f5f9",
        },
      },
      legend: {
        bgcolor: "rgba(4,6,13,0.68)",
        bordercolor: "rgba(148,163,184,0.18)",
        borderwidth: 1,
        font: { size: 10, color: "#cbd5e1" },
      },
      ...layout,
      xaxis: {
        gridcolor: "rgba(148,163,184,0.1)",
        zerolinecolor: "rgba(148,163,184,0.2)",
        linecolor: "rgba(148,163,184,0.22)",
        tickfont: { size: 10, color: "#94a3b8" },
        ...(layout.xaxis || {}),
      },
      yaxis: {
        gridcolor: "rgba(148,163,184,0.1)",
        zerolinecolor: "rgba(148,163,184,0.2)",
        linecolor: "rgba(148,163,184,0.22)",
        tickfont: { size: 10, color: "#94a3b8" },
        ...(layout.yaxis || {}),
      },
    };

    const mergedConfig = {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"],
      ...config,
    };

    import("plotly.js-dist-min").then((mod) => {
      if (!active || !node) return;
      plotlyModule = mod.default || mod;
      plotlyModule.react(node, data, mergedLayout, mergedConfig);
    });

    const observer = new ResizeObserver(() => {
      // The tab transition can unmount or purge the plot while a resize callback
      // is still queued; Plotly throws if the node is no longer a live plot div.
      if (!active || !plotlyModule || !node || !node.isConnected) return;
      if (!node.classList.contains("js-plotly-plot")) return;
      try {
        plotlyModule.Plots.resize(node);
      } catch {
        // Element is being removed by AnimatePresence; nothing to resize.
      }
    });
    observer.observe(node);

    return () => {
      active = false;
      observer.disconnect();
      if (plotlyModule && node) {
        plotlyModule.purge(node);
      }
    };
  }, [data, layout, config, height]);

  return (
    <div
      ref={containerRef}
      style={{ minHeight: height }}
      className={`w-full overflow-hidden rounded-xl ${className}`}
    />
  );
}
