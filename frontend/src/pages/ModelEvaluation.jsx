import React, { useEffect, useState } from 'react';
import { motion } from 'framer-motion';

import ModelSelector from '../components/ModelSelector';
import MetricCards from '../components/MetricCards';
import ROCCurveChart from '../components/ROCCurveChart';
import MethodologyAccordion from '../components/MethodologyAccordion';
import StatisticalFooter from '../components/StatisticalFooter';
import { getMetrics } from '../services/api';

export default function ModelEvaluation() {
  const [metrics, setMetrics] = useState(null);
  const [selectedModel, setSelectedModel] = useState('Ensemble');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    async function fetchMetrics() {
      try {
        const data = await getMetrics();
        setMetrics(data);
        setLoading(false);
      } catch (err) {
        setError('Failed to load evaluation metrics from the backend. Make sure the server is running.');
        setLoading(false);
      }
    }
    fetchMetrics();
  }, []);

  if (loading) {
    return (
      <div className="flex bg-medical-bg h-screen items-center justify-center text-accent flex-col gap-4">
        <svg className="animate-spin h-8 w-8 text-accent" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
          <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
          <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
        </svg>
        <span>Loading metrics...</span>
      </div>
    );
  }

  if (error) {
    return (
      <div className="max-w-4xl mx-auto p-10 mt-10 glass-card border border-red-500/50 text-red-300 text-center">
        {error}
      </div>
    );
  }

  // Map selector IDs back to metric keys (ensemble -> Ensemble, xgboost -> XGBoost, mlp -> MLP)
  const mapIds = {
    ensemble: 'Ensemble',
    xgboost: 'XGBoost',
    mlp: 'MLP'
  };

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      className="max-w-7xl mx-auto px-6 py-8 space-y-8"
    >
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-6">
        <div>
          <h1 className="text-3xl font-bold text-white mb-2 tracking-tight">Model Evaluation</h1>
          <p className="text-medical-muted text-sm max-w-xl">
            Retrospective analysis on the {metrics?.dataset?.name || 'holdout test set'}. 
            (n = {metrics?.dataset?.total_samples || 0} eyes). Displays bootstrap confidence intervals and statistical testing results.
          </p>
        </div>
        
        <div className="w-[380px]">
          <ModelSelector 
            value={Object.keys(mapIds).find(key => mapIds[key] === selectedModel)} 
            onChange={(id) => setSelectedModel(mapIds[id])} 
          />
        </div>
      </div>

      <MetricCards metricsData={metrics?.models} selectedModel={selectedModel} />

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-8">
          <ROCCurveChart rocData={metrics?.roc_curves} />
        </div>
        <div className="lg:col-span-4">
          <MethodologyAccordion />
        </div>
      </div>

      <StatisticalFooter statsData={metrics?.statistical_test} />
    </motion.div>
  );
}
