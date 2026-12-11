"use client";

import { useEffect, useRef, useState } from "react";
import { useSpring, useReducedMotion } from "framer-motion";

interface AnimatedNumberProps {
  value: number | null | undefined;
  decimals?: number;
  suffix?: string;
  prefix?: string;
  fallback?: string;
  className?: string;
}

export function AnimatedNumber({
  value,
  decimals = 3,
  suffix = "",
  prefix = "",
  fallback = "n/a",
  className = "",
}: AnimatedNumberProps) {
  const reduced = useReducedMotion();
  const isValid = typeof value === "number" && Number.isFinite(value);
  const spring = useSpring(isValid ? value : 0, {
    stiffness: 110,
    damping: 22,
    mass: 0.6,
  });
  const [display, setDisplay] = useState<string>(isValid ? value.toFixed(decimals) : fallback);
  const lastValid = useRef<number>(isValid ? value : 0);

  useEffect(() => {
    if (!isValid) {
      setDisplay(fallback);
      return;
    }
    lastValid.current = value;
    if (reduced) {
      setDisplay(value.toFixed(decimals));
      return;
    }
    spring.set(value);
  }, [value, isValid, decimals, fallback, reduced, spring]);

  useEffect(() => {
    if (reduced) return;
    const unsub = spring.on("change", (latest) => {
      if (Number.isFinite(latest)) {
        setDisplay(latest.toFixed(decimals));
      }
    });
    return () => unsub();
  }, [spring, decimals, reduced]);

  return (
    <span className={`font-mono tabular-nums ${className}`}>
      {isValid ? `${prefix}${display}${suffix}` : fallback}
    </span>
  );
}
