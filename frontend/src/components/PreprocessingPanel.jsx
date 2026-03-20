import React from 'react';
import { motion } from 'framer-motion';

/**
 * Side-by-side original vs CLAHE-preprocessed image panel.
 */
export default function PreprocessingPanel({ originalB64, preprocessedB64 }) {
  if (!originalB64 || !preprocessedB64) return null;

  const panels = [
    { label: 'Original', src: `data:image/jpeg;base64,${originalB64}`, accent: 'text-medical-subtle' },
    {
      label: 'Preprocessed', src: `data:image/jpeg;base64,${preprocessedB64}`,
      badge: 'CLAHE Enhanced',
      accent: 'text-accent',
    },
  ];

  return (
    <motion.div
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, ease: 'easeOut' }}
      className="glass-card p-5 space-y-4"
    >
      <div className="flex items-center gap-2">
        <div className="w-1 h-5 rounded-full bg-accent" />
        <h3 className="text-sm font-semibold text-medical-text">Live Preprocessing Panel</h3>
        <span className="badge bg-blue-900/40 text-accent ring-1 ring-blue-700/40 ml-auto">
          380 × 380
        </span>
      </div>

      <div className="grid grid-cols-2 gap-4">
        {panels.map(({ label, src, badge, accent }, idx) => (
          <motion.div
            key={label}
            initial={{ opacity: 0, x: idx === 0 ? -16 : 16 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ duration: 0.45, delay: idx * 0.1 }}
            className="space-y-2"
          >
            <div className="flex items-center justify-between">
              <p className={`text-xs font-semibold ${accent}`}>{label}</p>
              {badge && (
                <span className="badge bg-accent/10 text-accent ring-1 ring-accent/30 text-[10px]">{badge}</span>
              )}
            </div>
            <div className="relative overflow-hidden rounded-xl border border-medical-border aspect-square">
              <img
                src={src}
                alt={label}
                className="w-full h-full object-cover"
              />
              {idx === 1 && (
                <div className="absolute inset-0 pointer-events-none"
                  style={{ background: 'linear-gradient(135deg, rgba(56,189,248,0.05) 0%, transparent 100%)' }} />
              )}
            </div>
          </motion.div>
        ))}
      </div>

      <p className="text-[11px] text-medical-muted">
        Pipeline: Auto-crop → Resize 380×380 → CLAHE (clip_limit=2.0) → ImageNet Normalize
      </p>
    </motion.div>
  );
}
