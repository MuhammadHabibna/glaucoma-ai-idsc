import React, { useEffect, useState } from 'react';
import { motion } from 'framer-motion';

/**
 * Animated counter that counts from 0 to a target value.
 */
function AnimatedNumber({ value, decimals = 4 }) {
  const [display, setDisplay] = useState(0);
  useEffect(() => {
    let frame;
    let start = null;
    const duration = 1000;
    const from = 0;
    const to = value;
    const step = (ts) => {
      if (!start) start = ts;
      const progress = Math.min((ts - start) / duration, 1);
      const ease = 1 - Math.pow(1 - progress, 3);
      setDisplay(from + (to - from) * ease);
      if (progress < 1) frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [value]);
  return <span>{display.toFixed(decimals)}</span>;
}

const CDR_FIELDS = [
  { key: 'vertical_cdr',    label: 'Vertical CDR',    abbr: 'V-CDR',  color: '#60a5fa', glow: 'rgba(96,165,250,0.3)', threshold: 0.65, icon: '↕' },
  { key: 'horizontal_cdr', label: 'Horizontal CDR',  abbr: 'H-CDR',  color: '#34d399', glow: 'rgba(52,211,153,0.3)', threshold: 0.65, icon: '↔' },
  { key: 'area_cdr',       label: 'Area CDR',         abbr: 'A-CDR',  color: '#a78bfa', glow: 'rgba(167,139,250,0.3)', threshold: 0.50, icon: '⬤' },
  { key: 'mean_cdr',       label: 'Mean CDR',         abbr: 'M-CDR',  color: '#fb923c', glow: 'rgba(251,146,60,0.3)', threshold: 0.65, icon: '∅' },
];

export default function CDRMetricsCard({ cdr, contourOverlayB64 }) {
  if (!cdr) return null;

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, delay: 0.1 }}
      className="glass-card p-5 space-y-5"
    >
      <div className="flex items-center gap-2">
        <div className="w-1 h-5 rounded-full bg-purple-400" />
        <h3 className="text-sm font-semibold text-medical-text">Clinical Feature Extraction</h3>
        <span className="text-[10px] text-medical-muted ml-auto">Cup-to-Disc Ratio (CDR)</span>
      </div>

      {/* CDR Metrics Grid */}
      <div className="grid grid-cols-2 gap-3">
        {CDR_FIELDS.map(({ key, label, abbr, color, glow, threshold, icon }, i) => {
          const val = cdr[key] ?? 0;
          const elevated = val > threshold;
          return (
            <motion.div
              key={key}
              initial={{ opacity: 0, scale: 0.9 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ duration: 0.4, delay: i * 0.08 }}
              className="rounded-xl p-4 border border-medical-border relative overflow-hidden"
              style={{ background: 'rgba(30,41,59,0.8)' }}
            >
              <div
                className="absolute inset-0 opacity-20"
                style={{ background: `radial-gradient(ellipse at bottom right, ${glow}, transparent 70%)` }}
              />
              <div className="relative">
                <div className="flex items-center justify-between mb-1">
                  <span className="text-[10px] text-medical-muted uppercase tracking-wider">{label}</span>
                  <span className="text-lg">{icon}</span>
                </div>
                <div className="flex items-end gap-2">
                  <span className="text-2xl font-bold" style={{ color }}>
                    <AnimatedNumber value={val} decimals={3} />
                  </span>
                  {elevated && (
                    <motion.span
                      initial={{ scale: 0 }}
                      animate={{ scale: 1 }}
                      className="badge bg-red-900/40 text-red-300 ring-1 ring-red-700/40 mb-0.5 text-[9px]"
                    >
                      ↑ HIGH
                    </motion.span>
                  )}
                </div>
                {/* Progress bar */}
                <div className="mt-2 h-1.5 bg-medical-border rounded-full overflow-hidden">
                  <motion.div
                    initial={{ width: 0 }}
                    animate={{ width: `${Math.min(val, 1) * 100}%` }}
                    transition={{ duration: 1, ease: 'easeOut', delay: i * 0.08 }}
                    className="h-full rounded-full"
                    style={{ background: `linear-gradient(90deg, ${color}80, ${color})` }}
                  />
                </div>
                <div className="flex justify-between mt-1">
                  <span className="text-[9px] text-medical-muted">0.0</span>
                  <span className="text-[9px] text-medical-muted">Threshold: {threshold}</span>
                  <span className="text-[9px] text-medical-muted">1.0</span>
                </div>
              </div>
            </motion.div>
          );
        })}
      </div>

      {/* Contour Overlay Thumbnail */}
      {contourOverlayB64 && (
        <motion.div
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.4 }}
          className="space-y-2"
        >
          <p className="text-xs text-medical-muted flex items-center gap-2">
            <span className="w-3 h-3 rounded-full bg-green-400 inline-block" /> Optic Disc
            <span className="w-3 h-3 rounded-full bg-yellow-400 inline-block ml-2" /> Optic Cup
          </p>
          <div className="relative rounded-xl overflow-hidden border border-medical-border aspect-square max-w-[180px]">
            <img src={`data:image/jpeg;base64,${contourOverlayB64}`} alt="Segmentation" className="w-full h-full object-cover" />
          </div>
        </motion.div>
      )}
    </motion.div>
  );
}
