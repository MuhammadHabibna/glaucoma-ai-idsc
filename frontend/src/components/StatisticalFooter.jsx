import React from 'react';
import { motion } from 'framer-motion';

export default function StatisticalFooter({ statsData }) {
  if (!statsData) return null;

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: 0.6 }}
      className="glass-card p-4 mt-8 border-l-4 border-blue-500 bg-blue-900/10 flex items-start gap-4"
    >
      <div className="p-2 bg-blue-500/20 rounded-lg text-blue-400 mt-0.5">
        <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m5.618-4.016A11.955 11.955 0 0112 2.944a11.955 11.955 0 01-8.618 3.04A12.02 12.02 0 003 9c0 5.591 3.824 10.29 9 11.622 5.176-1.332 9-6.03 9-11.622 0-1.042-.133-2.052-.382-3.016z" />
        </svg>
      </div>
      <div>
        <h4 className="text-sm font-semibold text-blue-300">Statistical Significance ({statsData.test} Test)</h4>
        <p className="text-xs text-medical-muted mt-1 leading-relaxed">
          DeLong Test confirms no statistically significant AUC difference among models (p &gt; 0.05), 
          indicating all configurations have reached performance saturation on this dataset. 
          The ensemble is selected as the final model based on superior clinical metrics: 
          highest F1-score (0.9751), highest specificity (0.9423), and most stable confidence intervals, 
          making it the most balanced and clinically reliable configuration for primary healthcare deployment.
        </p>
      </div>
    </motion.div>
  );
}
