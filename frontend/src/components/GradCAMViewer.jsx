import React from 'react';
import { motion } from 'framer-motion';

export default function GradCAMViewer({ gradcam }) {
  if (!gradcam) return null;

  const { gradcam_overlay_b64, gradcam_prob } = gradcam;

  return (
    <motion.div
      initial={{ opacity: 0, scale: 0.95 }}
      animate={{ opacity: 1, scale: 1 }}
      transition={{ duration: 0.5, delay: 0.4 }}
      className="glass-card p-5 space-y-4 border-2 border-red-900/40 relative overflow-hidden"
    >
      <div className="absolute top-0 right-0 w-32 h-32 bg-red-500/10 blur-3xl rounded-full" />
      
      <div className="flex items-center gap-2 relative z-10">
        <div className="w-1 h-5 rounded-full bg-red-500" />
        <h3 className="text-sm font-semibold text-medical-text text-red-100">Explainable AI (Grad-CAM)</h3>
        <span className="badge bg-red-900/40 text-red-300 ring-1 ring-red-700/40 ml-auto flex items-center gap-1">
          <span className="w-1.5 h-1.5 rounded-full bg-red-400 animate-pulse" />
          Focus Areas
        </span>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6 relative z-10">
        <div className="space-y-3">
          <p className="text-xs text-medical-muted leading-relaxed">
            The Grad-CAM heatmap highlights the specific regions of the retinal image that 
            contributed most significantly to the Glaucoma prediction model.
          </p>
          <ul className="text-xs space-y-2 text-medical-text">
            <li className="flex items-start gap-2">
              <span className="w-3 h-3 rounded-sm bg-red-600 border border-red-400 mt-0.5" />
              <span><strong>Red/Dark Red:</strong> Highest contribution (Primary focus)</span>
            </li>
            <li className="flex items-start gap-2">
              <span className="w-3 h-3 rounded-sm bg-yellow-400 border border-yellow-200 mt-0.5" />
              <span><strong>Yellow/Orange:</strong> Moderate contribution</span>
            </li>
            <li className="flex items-start gap-2">
              <span className="w-3 h-3 rounded-sm bg-blue-600 border border-blue-400 mt-0.5" />
              <span><strong>Blue/Dark Blue:</strong> Minimal/No contribution</span>
            </li>
          </ul>
          <div className="p-3 bg-red-950/30 border border-red-900/50 rounded-lg mt-2">
            <p className="text-[11px] text-red-300 font-mono">
              Extraction Node: EfficientNet-B4 features.7 <br/>
              Activation Prob: {(gradcam_prob * 100).toFixed(1)}%
            </p>
          </div>
        </div>

        <div className="flex justify-center md:justify-end">
          <div className="relative w-full max-w-[240px] aspect-square rounded-2xl overflow-hidden border-2 border-medical-border shadow-glow-red">
            <img 
              src={`data:image/jpeg;base64,${gradcam_overlay_b64}`} 
              alt="Grad-CAM Overlay" 
              className="w-full h-full object-cover"
            />
            {/* Scanning line animation */}
            <motion.div 
              className="absolute left-0 right-0 h-0.5 bg-red-400/50 blur-[1px]"
              animate={{ top: ['0%', '100%', '0%'] }}
              transition={{ duration: 3, repeat: Infinity, ease: 'linear' }}
            />
          </div>
        </div>
      </div>
    </motion.div>
  );
}
