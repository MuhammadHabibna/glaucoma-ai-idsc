import React from 'react';
import { motion, AnimatePresence } from 'framer-motion';

/**
 * Animated quality gate alert component.
 * Shows green "passed" or red "rejected" state.
 */
export default function QualityGateAlert({ qualityScore, passed }) {
  if (qualityScore === null || qualityScore === undefined) return null;

  return (
    <AnimatePresence mode="wait">
      {passed ? (
        <motion.div
          key="passed"
          initial={{ opacity: 0, y: -12, scale: 0.96 }}
          animate={{ opacity: 1, y: 0, scale: 1 }}
          exit={{ opacity: 0, y: -8 }}
          transition={{ duration: 0.35 }}
          className="flex items-center gap-3 px-4 py-3 rounded-xl border border-green-800/50 bg-green-900/20"
        >
          <div className="w-8 h-8 rounded-full bg-green-500/20 flex items-center justify-center flex-shrink-0">
            <svg className="w-4 h-4 text-green-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
            </svg>
          </div>
          <div>
            <p className="text-sm font-semibold text-green-300">Quality Gate: PASSED</p>
            <p className="text-xs text-green-500 mt-0.5">
              Score: <strong>{qualityScore.toFixed(1)}</strong>/5.0 — Image accepted for clinical analysis
            </p>
          </div>
          <div className="ml-auto flex items-center gap-1">
            {[1, 2, 3, 4, 5].map((i) => (
              <div
                key={i}
                className={`w-2 h-5 rounded-sm transition-all ${
                  i <= Math.round(qualityScore) ? 'bg-green-400' : 'bg-medical-border'
                }`}
                style={{ height: `${10 + i * 4}px` }}
              />
            ))}
          </div>
        </motion.div>
      ) : (
        <motion.div
          key="rejected"
          initial={{ opacity: 0, y: -12, scale: 0.96 }}
          animate={{ opacity: 1, y: 0, scale: 1 }}
          exit={{ opacity: 0, y: -8 }}
          transition={{ duration: 0.35 }}
          className="flex items-center gap-3 px-4 py-3 rounded-xl border border-red-800/60 bg-red-900/20 shadow-glow-red"
        >
          <motion.div
            animate={{ scale: [1, 1.15, 1] }}
            transition={{ duration: 1.5, repeat: Infinity }}
            className="w-8 h-8 rounded-full bg-red-500/20 flex items-center justify-center flex-shrink-0"
          >
            <svg className="w-4 h-4 text-red-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
            </svg>
          </motion.div>
          <div>
            <motion.p
              animate={{ opacity: [1, 0.5, 1] }}
              transition={{ duration: 1.8, repeat: Infinity }}
              className="text-sm font-bold text-red-300"
            >
              ⚠ AMBIGUOUS/LOW QUALITY: Image rejected for clinical safety
            </motion.p>
            <p className="text-xs text-red-500 mt-0.5">
              Score: <strong>{qualityScore.toFixed(1)}</strong>/5.0 — Minimum threshold: 3.0 — Please upload a clearer image
            </p>
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
