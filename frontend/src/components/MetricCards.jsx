import React from 'react';
import { motion, AnimatePresence } from 'framer-motion';

const METRICS_META = [
  { 
    key: 'auc_roc', 
    label: 'AUC-ROC', 
    desc: 'Kemampuan membedakan Glaucoma/Normal', 
    interpretation: 'Mendekati 1.0 berarti model sangat handal dalam memisahkan kasus positif (GON+) dan kasus negatif (GON-).' 
  },
  { 
    key: 'accuracy', 
    label: 'Accuracy', 
    desc: 'Proporsi tebakan keseluruhan yang benar', 
    interpretation: 'Akurasi 0.96 berarti 96% dari seluruh tebakan model (baik Glaucoma maupun Normal) adalah tepat.' 
  },
  { 
    key: 'f1_score', 
    label: 'F1 Score', 
    desc: 'Rata-rata harmonik Precision & Recall', 
    interpretation: 'Score F1 tinggi penting pada data medis agar tidak terlalu banyak False Positive atau False Negative.' 
  },
  { 
    key: 'sensitivity', 
    label: 'Sensitivity (Recall)', 
    desc: 'Target: Deteksi kasus Glaucoma', 
    interpretation: 'SANGAT PENTING: Sensitivitas 0.98 berarti model berhasil mendeteksi 98% penderita Glaucoma (Sangat meminimalisir False Negative).' 
  },
  { 
    key: 'specificity', 
    label: 'Specificity', 
    desc: 'Target: Deteksi pasien Normal', 
    interpretation: 'Spesifisitas 0.94 berarti model akurat tidak salah mendiagnosis mata sehat sebagai penyakit (Meminimalisir rujukan yang tidak perlu / False Positive).' 
  },
];

export default function MetricCards({ metricsData, selectedModel }) {
  const [hoveredMetric, setHoveredMetric] = React.useState(null);

  if (!metricsData) return null;
  const data = metricsData[selectedModel];
  if (!data) return null;

  return (
    <div className="grid grid-cols-1 md:grid-cols-3 lg:grid-cols-5 gap-4 relative z-10">
      {METRICS_META.map(({ key, label, desc, interpretation }, i) => {
        const val = data[key];
        const pct = (val * 100).toFixed(1);
        const ci = data.ci_95?.[key];

        return (
          <motion.div
            key={key}
            initial={{ opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.4, delay: i * 0.1 }}
            className={`glass-card p-4 relative overflow-visible group hover:border-${selectedModel === 'Ensemble' ? 'blue' : 'medical'}-500/50 transition-colors`}
          >
            <div className="flex justify-between items-start mb-2">
              <span className="text-xs font-semibold text-medical-subtle uppercase tracking-wider">{label}</span>
              <div 
                className="relative cursor-pointer"
                onMouseEnter={() => setHoveredMetric(key)}
                onMouseLeave={() => setHoveredMetric(null)}
              >
                <div className="w-5 h-5 rounded-full bg-medical-border text-xs flex items-center justify-center text-medical-muted hover:bg-accent hover:text-white transition-colors">
                  ?
                </div>
                <AnimatePresence>
                  {hoveredMetric === key && (
                    <motion.div 
                      initial={{ opacity: 0, scale: 0.9, y: 5 }}
                      animate={{ opacity: 1, scale: 1, y: 0 }}
                      exit={{ opacity: 0, scale: 0.9, y: 5 }}
                      className="absolute right-0 top-7 w-64 p-3 glass-card bg-medical-card border border-medical-border/80 shadow-2xl z-50 text-xs sm:right-auto sm:left-1/2 sm:-translate-x-1/2"
                    >
                      <strong className="text-white block mb-1">{desc}</strong>
                      <span className="text-accent leading-relaxed">{interpretation}</span>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
            </div>
            
            <div className="flex items-end gap-2">
              <span className="text-3xl font-bold text-white group-hover:text-accent transition-colors">
                {pct}%
              </span>
            </div>
            
            {ci && (
              <div className="mt-2 text-[10px] text-medical-muted">
                95% CI: [{(ci[0] * 100).toFixed(1)}, {(ci[1] * 100).toFixed(1)}]
              </div>
            )}
            
            {/* Background glow */}
            <div className={`absolute bottom-0 right-0 w-24 h-24 blur-2xl rounded-full opacity-0 group-hover:opacity-10 transition-opacity pointer-events-none ${selectedModel === 'Ensemble' ? 'bg-blue-400' : 'bg-medical-muted'}`} />
          </motion.div>
        );
      })}
    </div>
  );
}
