import React from 'react';
import { motion, AnimatePresence } from 'framer-motion';

/**
 * MC Dropout uncertainty progress bar.
 * Shows "AMBIGUOUS: REFER TO DOCTOR SPECIALIST" when variance > threshold.
 */
export default function UncertaintyBar({ uncertainty }) {
  if (!uncertainty) return null;

  const { variance, threshold, is_ambiguous, uncertainty_pct, uncertainty_level } = uncertainty;
  const levelColors = {
    LOW:    { bar: '#22c55e', text: 'text-green-400', bg: 'bg-green-900/20', border: 'border-green-800/40' },
    MEDIUM: { bar: '#f59e0b', text: 'text-yellow-400', bg: 'bg-yellow-900/20', border: 'border-yellow-800/40' },
    HIGH:   { bar: '#ef4444', text: 'text-red-400', bg: 'bg-red-900/20', border: 'border-red-800/40' },
  };
  const colors = levelColors[uncertainty_level] || levelColors.LOW;

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, delay: 0.2 }}
      className="glass-card p-5 space-y-4"
    >
      <div className="flex items-center gap-2">
        <div className="w-1 h-5 rounded-full bg-yellow-400" />
        <h3 className="text-sm font-semibold text-medical-text">Uncertainty Estimation</h3>
        <span className="text-[10px] text-medical-muted ml-auto">MC Dropout · 1000 passes</span>
      </div>

      {/* Ambiguous Alert */}
      <AnimatePresence>
        {is_ambiguous && (
          <motion.div
            key="ambiguous"
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: 'auto' }}
            exit={{ opacity: 0, height: 0 }}
            className={`flex items-center gap-3 px-4 py-3 rounded-xl border ${colors.bg} ${colors.border} overflow-hidden`}
          >
            <motion.div
              animate={{ opacity: [1, 0.3, 1] }}
              transition={{ duration: 1.4, repeat: Infinity }}
              className="w-2.5 h-2.5 rounded-full bg-red-400 flex-shrink-0"
            />
            <p className={`text-sm font-bold ${colors.text}`}>
              AMBIGUOUS: REFER TO DOCTOR SPECIALIST
            </p>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Progress Bar */}
      <div className="space-y-2">
        <div className="flex justify-between text-xs">
          <span className="text-medical-muted">Model Uncertainty Level</span>
          <span className={`font-semibold ${colors.text}`}>{uncertainty_level}</span>
        </div>
        <div className="h-3 bg-medical-border rounded-full overflow-hidden">
          <motion.div
            initial={{ width: 0 }}
            animate={{ width: `${uncertainty_pct}%` }}
            transition={{ duration: 1, ease: 'easeOut', delay: 0.3 }}
            className="h-full rounded-full"
            style={{
              background: `linear-gradient(90deg, ${colors.bar}80, ${colors.bar})`,
              boxShadow: `0 0 10px ${colors.bar}60`,
            }}
          />
        </div>
        <div className="flex justify-between text-[10px] text-medical-muted">
          <span>Low</span>
          <span>Threshold: {(threshold * 100).toFixed(1)}%</span>
          <span>High</span>
        </div>
      </div>

      {/* Raw stats */}
      <div className="flex gap-6 text-xs text-medical-muted border-t border-medical-border pt-3">
        <div>
          <span className="text-medical-subtle">Variance: </span>
          <span className="font-mono text-medical-text">{variance?.toFixed(6)}</span>
        </div>
        <div>
          <span className="text-medical-subtle">Threshold: </span>
          <span className="font-mono text-medical-text">{threshold?.toFixed(4)}</span>
        </div>
        <div>
          <span className="text-medical-subtle">Score: </span>
          <span className={`font-mono font-semibold ${colors.text}`}>{uncertainty_pct?.toFixed(1)}%</span>
        </div>
      </div>
    </motion.div>
  );
}
