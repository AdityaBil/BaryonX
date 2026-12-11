"use client";

interface AnimatedNumberProps {
  value: number | null | undefined;
  decimals?: number;
  suffix?: string;
  prefix?: string;
  fallback?: string;
  className?: string;
}

/**
 * Numeric readout for scientific values.
 *
 * It always shows the exact value (no spring interpolation, which would display
 * in-between numbers while it settles). A short CSS fade marks a value change.
 */
export function AnimatedNumber({
  value,
  decimals = 3,
  suffix = "",
  prefix = "",
  fallback = "n/a",
  className = "",
}: AnimatedNumberProps) {
  const isValid = typeof value === "number" && Number.isFinite(value);

  return (
    <span
      key={isValid ? `${prefix}${value}${suffix}` : "na"}
      className={`value-fade font-mono tabular-nums ${className}`}
    >
      {isValid ? `${prefix}${value.toFixed(decimals)}${suffix}` : fallback}
    </span>
  );
}
