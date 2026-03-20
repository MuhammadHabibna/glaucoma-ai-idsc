import React, { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';

const CLASSIFIERS = [
  { id: 'ensemble', label: 'Hybrid Ensemble', tag: 'Recommended', tagColor: 'text-accent', info: 'Combines CNN features with Clinical CDR to achieve highest accuracy and robustness via Soft-Voting.' },
  { id: 'xgboost', label: 'XGBoost',          tag: 'Tree-based',  tagColor: 'text-purple-300', info: 'Gradient Boosting decision trees. Excellent at tabular data but slightly less nuanced for raw image patterns.' },
  { id: 'mlp',     label: 'MLP Neural Net',   tag: 'Deep Learning', tagColor: 'text-green-300', info: 'Multi-layer Perceptron. Captures complex non-linear relationships in the extracted CNN embeddings.' },
];

export default function ModelSelector({ value, onChange }) {
  const [hoveredInfo, setHoveredInfo] = useState(null);

  return (
    <div className="glass-card p-4 space-y-3">
      <div className="flex items-center gap-2">
        <div className="w-1 h-5 rounded-full bg-yellow-400" />
        <h3 className="text-sm font-semibold text-medical-text">Classifier Selection</h3>
      </div>
      <div className="flex gap-2">
        {CLASSIFIERS.map(({ id, label, tag, tagColor, info }) => (
          <button
            key={id}
            onClick={() => onChange(id)}
            className={`relative flex-1 rounded-xl py-3 px-3 text-center transition-all duration-200
              text-sm font-medium border
              ${value === id
                ? 'border-blue-500/60 text-white'
                : 'border-medical-border text-medical-muted hover:border-medical-subtle hover:text-medical-text'
              }`}
          >
            {value === id && (
              <motion.div
                layoutId="modelPill"
                className="absolute inset-0 rounded-xl"
                style={{ background: 'linear-gradient(135deg, rgba(37,99,235,0.4), rgba(2,132,199,0.3))' }}
                transition={{ type: 'spring', stiffness: 400, damping: 30 }}
              />
            )}
            <div className="relative z-10">
              <div>{label}</div>
              <div className={`text-[10px] mt-0.5 font-normal ${value === id ? tagColor : 'text-medical-muted'}`}>{tag}</div>
            </div>
            
            <div 
              className="absolute top-2 right-2 w-4 h-4 rounded-full border border-medical-border/60 text-[9px] flex items-center justify-center text-medical-muted hover:bg-medical-border transition-colors cursor-help z-20"
              onMouseEnter={() => setHoveredInfo(id)}
              onMouseLeave={() => setHoveredInfo(null)}
            >
              i
            </div>
            
            <AnimatePresence>
              {hoveredInfo === id && (
                <motion.div 
                  initial={{ opacity: 0, y: -5, scale: 0.95 }}
                  animate={{ opacity: 1, y: 0, scale: 1 }}
                  exit={{ opacity: 0, y: -5, scale: 0.95 }}
                  className="absolute bottom-full left-1/2 -translate-x-1/2 mb-3 w-48 p-2 glass-card bg-medical-card border border-medical-border/80 shadow-2xl z-50 text-[10px] text-left leading-relaxed text-medical-text normal-case pointer-events-none"
                >
                  {info}
                </motion.div>
              )}
            </AnimatePresence>
          </button>
        ))}
      </div>
    </div>
  );
}
