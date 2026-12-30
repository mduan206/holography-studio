import React, { useEffect, useState } from 'react';

interface NumericInputProps {
  value: number;
  onChange: (val: number) => void;
  min?: number;
  max?: number;
  step?: number;
  decimals?: number;
  allowEmpty?: boolean;
  placeholder?: string;
  className?: string;
  title?: string;
  list?: string;
}

/**
 * Decimal-safe controlled numeric input for scientific parameters (confidence, Z, diameter, FPS).
 * Prevents React from stripping trailing decimal points ("0." -> "0") or turning "0.5" into "05" -> clamped max (1).
 */
export const NumericInput: React.FC<NumericInputProps> = ({
  value,
  onChange,
  min,
  max,
  step,
  decimals,
  placeholder,
  className = '',
  title,
  list,
}) => {
  const formatVal = (v: number) => {
    if (!Number.isFinite(v)) return '';
    if (decimals !== undefined) return Number(v.toFixed(decimals)).toString();
    return String(v);
  };

  const [text, setText] = useState<string>(() => formatVal(value));
  const [focused, setFocused] = useState(false);

  // Sync external updates (e.g. slider drag, reset button) when user isn't actively typing
  useEffect(() => {
    if (!focused) {
      setText(formatVal(value));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value, focused]);

  const clamp = (n: number) => {
    let out = n;
    if (min !== undefined) out = Math.max(min, out);
    if (max !== undefined) out = Math.min(max, out);
    return out;
  };

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const raw = e.target.value;
    // Allow intermediate editing states: "", "-", ".", "0.", "-0."
    if (!/^-?\d*\.?\d*$/.test(raw)) return;
    setText(raw);

    if (raw === '' || raw === '-' || raw === '.' || raw === '-.' || raw.endsWith('.')) {
      return;
    }
    const parsed = Number(raw);
    if (Number.isFinite(parsed)) {
      // Only clamp immediately if the parsed number is within bounds; otherwise wait for blur
      // so typing e.g. "10000" when min=1 works smoothly without premature clamping.
      if ((min === undefined || parsed >= min) && (max === undefined || parsed <= max)) {
        onChange(parsed);
      } else if (max !== undefined && parsed > max && !raw.startsWith('0')) {
        onChange(clamp(parsed));
      }
    }
  };

  const commit = () => {
    setFocused(false);
    const trimmed = text.trim();
    if (trimmed === '' || trimmed === '-' || trimmed === '.') {
      const fallback = min !== undefined ? min : 0;
      onChange(fallback);
      setText(formatVal(fallback));
      return;
    }
    const parsed = Number(trimmed);
    if (!Number.isFinite(parsed)) {
      setText(formatVal(value));
      return;
    }
    const clamped = clamp(parsed);
    onChange(clamped);
    setText(formatVal(clamped));
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter') {
      e.currentTarget.blur();
      return;
    }
    if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
      e.preventDefault();
      const delta = (step ?? 1) * (e.key === 'ArrowUp' ? 1 : -1);
      const base = Number.isFinite(Number(text)) && text.trim() !== '' ? Number(text) : value;
      const next = clamp(Number((base + delta).toFixed(decimals ?? 6)));
      onChange(next);
      setText(formatVal(next));
    }
  };

  return (
    <input
      type="text"
      inputMode="decimal"
      list={list}
      value={text}
      placeholder={placeholder}
      title={title}
      onFocus={(e) => {
        setFocused(true);
        e.currentTarget.select();
      }}
      onChange={handleChange}
      onBlur={commit}
      onKeyDown={handleKeyDown}
      className={className}
    />
  );
};
