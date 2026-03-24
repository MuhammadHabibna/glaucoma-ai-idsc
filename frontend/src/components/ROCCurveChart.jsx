import React, { useMemo } from 'react';
import { motion } from 'framer-motion';
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend, ReferenceLine
} from 'recharts';

const CustomTooltip = ({ active, payload, label }) => {
  if (active && payload && payload.length) {
    return (
      <div className="glass-card p-3 border border-medical-border text-xs shadow-xl">
        <p className="font-semibold text-white mb-2 pb-1 border-b border-medical-border">False Positive Rate: {label}</p>
        {payload.map((entry, index) => (
          <div key={`item-${index}`} className="flex items-center gap-2 my-1" style={{ color: entry.color }}>
            <span className="w-2 h-2 rounded-full" style={{ backgroundColor: entry.color }} />
            <span>{entry.name}:</span>
            <span className="font-mono ml-auto">{(entry.value).toFixed(3)}</span>
          </div>
        ))}
      </div>
    );
  }
  return null;
};

export default function ROCCurveChart({ rocData }) {
  if (!rocData) return null;

  // Flatten data for Recharts: [{ fpr: 0.1, xgb: 0.8, mlp: 0.85, ens: 0.9 }, ...]
  const chartData = useMemo(() => {
    if (!rocData.Ensemble) return [];
    return rocData.Ensemble.map((pt, i) => ({
      fpr: pt.fpr,
      XGBoost: rocData.XGBoost?.[i]?.tpr,
      MLP: rocData.MLP?.[i]?.tpr,
      Ensemble: pt.tpr,
    }));
  }, [rocData]);

  return (
    <motion.div
      initial={{ opacity: 0, scale: 0.98 }}
      animate={{ opacity: 1, scale: 1 }}
      transition={{ duration: 0.5, delay: 0.2 }}
      className="glass-card p-5 h-[400px] flex flex-col"
    >
      <div className="flex items-center gap-2 mb-4">
        <div className="w-1 h-5 rounded-full bg-blue-500" />
        <h3 className="text-sm font-semibold text-medical-text">Receiver Operating Characteristic (ROC)</h3>
        <span className="badge bg-medical-card border-medical-border text-medical-muted ml-auto">Test Set Evaluation</span>
      </div>
      
      <div className="flex-1 w-full min-h-0">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={chartData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.5} />
            <XAxis 
              dataKey="fpr" 
              type="number" 
              tickCount={6} 
              domain={[0, 1]} 
              tick={{ fill: '#94a3b8', fontSize: 11 }}
              tickFormatter={(v) => v.toFixed(1)}
              label={{ value: 'False Positive Rate (1 - Specificity)', position: 'insideBottom', offset: -5, fill: '#94a3b8', fontSize: 11 }}
            />
            <YAxis 
              tick={{ fill: '#94a3b8', fontSize: 11 }}
              domain={[0, 1]}
              label={{ value: 'True Positive Rate (Sensitivity)', angle: -90, position: 'insideLeft', offset: 15, fill: '#94a3b8', fontSize: 11 }}
            />
            <Tooltip content={<CustomTooltip />} />
            <Legend verticalAlign="top" height={36} iconType="circle" wrapperStyle={{ fontSize: '12px' }} />
            
            <ReferenceLine segment={[{x:0, y:0}, {x:1, y:1}]} stroke="#64748b" strokeDasharray="4 4" />
            
            <Line type="monotone" dataKey="XGBoost" stroke="#a78bfa" strokeWidth={2} dot={false} activeDot={{ r: 4 }} />
            <Line type="monotone" dataKey="MLP" stroke="#34d399" strokeWidth={2} dot={false} activeDot={{ r: 4 }} />
            <Line type="monotone" dataKey="Ensemble" stroke="#60a5fa" strokeWidth={3} dot={false} activeDot={{ r: 6, stroke: '#1d4ed8' }} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </motion.div>
  );
}
