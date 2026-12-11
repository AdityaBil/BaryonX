"use client";

import { useMemo } from "react";
import katex from "katex";

interface MathBlockProps {
  tex: string;
  display?: boolean;
  className?: string;
}

export function MathBlock({ tex, display = false, className = "" }: MathBlockProps) {
  const html = useMemo(() => {
    try {
      return katex.renderToString(tex, {
        displayMode: display,
        throwOnError: false,
        strict: false,
      });
    } catch {
      return tex;
    }
  }, [tex, display]);

  if (display) {
    return (
      <div
        className={`my-3 overflow-x-auto rounded-lg border border-slate-800/80 bg-abyss/70 px-4 py-3 text-center ${className}`}
        dangerouslySetInnerHTML={{ __html: html }}
      />
    );
  }
  return <span className={className} dangerouslySetInnerHTML={{ __html: html }} />;
}
