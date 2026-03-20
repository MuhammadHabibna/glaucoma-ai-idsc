import React from 'react';
import { motion, AnimatePresence } from 'framer-motion';

/**
 * Animated toggle: "Single Eye" ↔ "Patient-Level"
 */
export default function PatientToggle({ value, onChange }) {
  return (
    <div className="flex items-center gap-4">
      <span className={`text-sm font-medium transition-colors ${!value ? 'text-accent' : 'text-medical-muted'}`}>
        Single Eye
      </span>

      <button
        onClick={() => onChange(!value)}
        className={`relative w-14 h-7 rounded-full transition-all duration-300 focus:outline-none ${
          value ? 'bg-blue-600' : 'bg-medical-border'
        }`}
      >
        <motion.div
          layout
          className="absolute top-0.5 left-0.5 w-6 h-6 rounded-full bg-white shadow-lg"
          animate={{ x: value ? 28 : 0 }}
          transition={{ type: 'spring', stiffness: 500, damping: 35 }}
        />
      </button>

      <span className={`text-sm font-medium transition-colors ${value ? 'text-accent' : 'text-medical-muted'}`}>
        Patient-Level
        <AnimatePresence>
          {value && (
            <motion.span
              initial={{ opacity: 0, scale: 0.8 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.8 }}
              className="ml-2 badge bg-blue-900/40 text-accent ring-1 ring-blue-700/50"
            >
              OD + OS
            </motion.span>
          )}
        </AnimatePresence>
      </span>
    </div>
  );
}
