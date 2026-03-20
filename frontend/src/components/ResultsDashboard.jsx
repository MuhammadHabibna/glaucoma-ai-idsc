import React from 'react';
import { motion, AnimatePresence } from 'framer-motion';

/**
 * Animated circular probability ring + final classification card.
 */
function CircleProgress({ probability, isGlaucoma }) {
  const radius = 54;
  const circ = 2 * Math.PI * radius;
  const offset = circ - probability * circ;
  const color = isGlaucoma ? '#ef4444' : '#22c55e';

  return (
    <div className="relative w-36 h-36 flex items-center justify-center">
      <svg className="w-36 h-36 -rotate-90 absolute">
        <circle cx="72" cy="72" r={radius} fill="none" stroke="rgba(255,255,255,0.05)" strokeWidth="10" />
        <motion.circle
          cx="72" cy="72" r={radius}
          fill="none"
          stroke={color}
          strokeWidth="10"
          strokeLinecap="round"
          strokeDasharray={circ}
          initial={{ strokeDashoffset: circ }}
          animate={{ strokeDashoffset: offset }}
          transition={{ duration: 1.2, ease: 'easeOut' }}
          style={{ filter: `drop-shadow(0 0 8px ${color}80)` }}
        />
      </svg>
      <div className="relative text-center">
        <motion.div
          initial={{ opacity: 0, scale: 0.5 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 0.5, delay: 0.3 }}
          className="text-2xl font-bold"
          style={{ color }}
        >
          {Math.round(probability * 100)}%
        </motion.div>
        <div className="text-[10px] text-medical-muted mt-0.5">Probability</div>
      </div>
    </div>
  );
}

export default function ResultsDashboard({ result }) {
  if (!result) return null;

  const { classification, xgb_probability, mlp_probability, ensemble_probability, classifier, quality_score } = result;
  const isGlaucoma = classification?.is_glaucoma;
  const prob = classification?.probability ?? 0;

  const probsRow = [
    { label: 'XGBoost', value: xgb_probability, color: '#a78bfa' },
    { label: 'MLP',     value: mlp_probability, color: '#34d399' },
    { label: 'Ensemble', value: ensemble_probability, color: '#60a5fa' },
  ];

  return (
    <AnimatePresence>
      <motion.div
        key="results"
        initial={{ opacity: 0, y: 24 }}
        animate={{ opacity: 1, y: 0 }}
        exit={{ opacity: 0 }}
        transition={{ duration: 0.6, ease: 'easeOut' }}
        className={`glass-card p-6 space-y-6 border-2 ${
          isGlaucoma ? 'border-red-700/40 border-glow-red' : 'border-green-700/40 border-glow-green'
        }`}
      >
        {/* Header */}
        <div className="flex items-center gap-3">
          <div className="w-1 h-6 rounded-full" style={{ background: isGlaucoma ? '#ef4444' : '#22c55e' }} />
          <h3 className="text-sm font-semibold text-medical-text">Medical Safety Dashboard</h3>
          <span className={`badge ml-auto ${isGlaucoma ? 'badge-glaucoma' : 'badge-normal'}`}>
            {classifier?.toUpperCase()}
          </span>
        </div>

        {/* Main Result */}
        <div className="flex items-center gap-8">
          <CircleProgress probability={prob} isGlaucoma={isGlaucoma} />

          <div className="flex-1 space-y-3">
            <motion.div
              initial={{ opacity: 0, x: 16 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ delay: 0.4, duration: 0.5 }}
            >
              <div className="text-xs text-medical-muted uppercase tracking-wider mb-1">Diagnosis</div>
              <div
                className={`text-3xl font-black tracking-tight ${isGlaucoma ? 'text-red-400' : 'text-green-400'}`}
                style={{
                  textShadow: isGlaucoma
                    ? '0 0 30px rgba(239,68,68,0.5)'
                    : '0 0 30px rgba(34,197,94,0.5)',
                }}
              >
                {isGlaucoma ? 'GLAUCOMA' : 'NORMAL'}
              </div>
              <div className="text-sm text-medical-muted mt-1">
                Confidence: <span className="text-white font-semibold">{Math.round((classification?.confidence ?? 0) * 100)}%</span>
                {' · '} Threshold: {classification?.threshold?.toFixed(3)}
              </div>
            </motion.div>

            {/* Mini probability bars */}
            <div className="space-y-2">
              {probsRow.map(({ label, value, color }, i) => (
                <motion.div
                  key={label}
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  transition={{ delay: 0.5 + i * 0.1 }}
                  className="flex items-center gap-2"
                >
                  <span className="text-[11px] text-medical-muted w-16">{label}</span>
                  <div className="flex-1 h-1.5 bg-medical-border rounded-full overflow-hidden">
                    <motion.div
                      initial={{ width: 0 }}
                      animate={{ width: `${(value ?? 0) * 100}%` }}
                      transition={{ duration: 0.8, ease: 'easeOut', delay: 0.5 + i * 0.1 }}
                      className="h-full rounded-full"
                      style={{ background: color }}
                    />
                  </div>
                  <span className="text-[11px] font-mono w-10 text-right" style={{ color }}>
                    {((value ?? 0) * 100).toFixed(1)}%
                  </span>
                </motion.div>
              ))}
            </div>
          </div>
        </div>

        {/* Warning for glaucoma */}
        {isGlaucoma && (
          <motion.div
            initial={{ opacity: 0, scale: 0.96 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ delay: 0.7 }}
            className="flex items-center gap-3 px-4 py-3 rounded-xl bg-red-950/40 border border-red-800/50"
          >
            <svg className="w-5 h-5 text-red-400 flex-shrink-0" fill="currentColor" viewBox="0 0 20 20">
              <path fillRule="evenodd"
                d="M8.257 3.099c.765-1.36 2.722-1.36 3.486 0l5.58 9.92c.75 1.334-.213 2.98-1.742 2.98H4.42c-1.53 0-2.493-1.646-1.743-2.98l5.58-9.92zM11 13a1 1 0 11-2 0 1 1 0 012 0zm-1-8a1 1 0 00-1 1v3a1 1 0 002 0V6a1 1 0 00-1-1z"
                clipRule="evenodd" />
            </svg>
            <p className="text-sm text-red-300">
              <strong>Clinical Alert:</strong> This result indicates elevated Glaucoma risk. 
              Please correlate with clinical examination. Refer to ophthalmologist.
            </p>
          </motion.div>
        )}
      </motion.div>
    </AnimatePresence>
  );
}
