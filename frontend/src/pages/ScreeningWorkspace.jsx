import React from 'react';
import { motion } from 'framer-motion';

import PatientToggle from '../components/PatientToggle';
import ImageUpload from '../components/ImageUpload';
import QualityGateAlert from '../components/QualityGateAlert';
import PreprocessingPanel from '../components/PreprocessingPanel';
import CDRMetricsCard from '../components/CDRMetricsCard';
import ModelSelector from '../components/ModelSelector';
import ResultsDashboard from '../components/ResultsDashboard';
import UncertaintyBar from '../components/UncertaintyBar';
import GradCAMViewer from '../components/GradCAMViewer';
import { predictSingle, predictPatient } from '../services/api';

export default function ScreeningWorkspace() {
  const [isPatientLevel, setIsPatientLevel] = React.useState(false);
  const [classifier, setClassifier] = React.useState('ensemble');
  
  const [fileOD, setFileOD] = React.useState(null);
  const [fileOS, setFileOS] = React.useState(null);
  const [fileSingle, setFileSingle] = React.useState(null);
  
  const [status, setStatus] = React.useState('idle'); // idle | analyzing | error
  const [errorMsg, setErrorMsg] = React.useState('');
  const [result, setResult] = React.useState(null);

  // Reset state when toggle changes
  React.useEffect(() => {
    setResult(null);
    setStatus('idle');
    setErrorMsg('');
  }, [isPatientLevel]);

  const canAnalyze = isPatientLevel 
    ? (fileOD && fileOS && status !== 'analyzing')
    : (fileSingle && status !== 'analyzing');

  const handleAnalyze = async () => {
    setStatus('analyzing');
    setErrorMsg('');
    setResult(null);

    try {
      let data;
      if (isPatientLevel) {
        data = await predictPatient(fileOD, fileOS, classifier);
      } else {
        data = await predictSingle(fileSingle, classifier);
      }
      setResult(data);
      setStatus('idle');
    } catch (err) {
      setErrorMsg(err.response?.data?.detail || err.message || 'An error occurred during analysis.');
      setStatus('error');
    }
  };

  const handleReset = () => {
    setFileOD(null);
    setFileOS(null);
    setFileSingle(null);
    setResult(null);
    setStatus('idle');
    setErrorMsg('');
  };

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      className="max-w-7xl mx-auto px-6 py-8 space-y-8 min-h-screen"
    >
      {/* Header & Controls */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-6">
        <div>
          <h1 className="text-3xl font-bold text-white mb-2 tracking-tight">AI Screening Workspace</h1>
          <p className="text-medical-muted text-sm max-w-xl">
            Upload retinal fundus images for automated Glaucoma detection. 
            The system applies quality gating, extracts clinical CDR features, and generates an ensemble prediction with uncertainty estimation.
          </p>
        </div>
        
        <div className="glass-card p-4 flex items-center justify-center">
          <PatientToggle value={isPatientLevel} onChange={setIsPatientLevel} />
        </div>
      </div>

      {/* Main Layout Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        
        {/* Left Column: Input & Preprocessing */}
        <div className="lg:col-span-5 space-y-6">
          <div className="glass-card p-5 space-y-4">
            <h2 className="text-base font-semibold text-white flex items-center gap-2">
              <svg className="w-5 h-5 text-accent" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z" />
              </svg>
              Image Acquisition
            </h2>
            
            {isPatientLevel ? (
              <div className="grid grid-cols-2 gap-4">
                <ImageUpload file={fileOD} onChange={setFileOD} label="Right Eye (OD)" disabled={status === 'analyzing'} />
                <ImageUpload file={fileOS} onChange={setFileOS} label="Left Eye (OS)" disabled={status === 'analyzing'} />
              </div>
            ) : (
              <ImageUpload file={fileSingle} onChange={setFileSingle} label="Fundus Image" disabled={status === 'analyzing'} />
            )}

            <ModelSelector value={classifier} onChange={setClassifier} />

            <div className="pt-2 flex gap-3">
              <button
                onClick={handleAnalyze}
                disabled={!canAnalyze}
                className={`flex-1 py-3 px-4 rounded-xl font-bold flex items-center justify-center gap-2 transition-all duration-300
                  ${canAnalyze 
                    ? 'bg-blue-600 hover:bg-blue-500 text-white shadow-glow-blue' 
                    : 'bg-medical-card border border-medical-border text-medical-muted cursor-not-allowed'
                  }`}
              >
                {status === 'analyzing' ? (
                  <>
                    <svg className="animate-spin -ml-1 mr-2 h-5 w-5 text-white" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                    </svg>
                    Analyzing Pipeline...
                  </>
                ) : 'Run Clinical Analysis'}
              </button>
              
              {(result || errorMsg) && (
                <button
                  onClick={handleReset}
                  className="px-4 py-3 rounded-xl border border-medical-border hover:bg-medical-border text-medical-text transition-colors"
                  aria-label="Reset workspace"
                >
                  <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15" />
                  </svg>
                </button>
              )}
            </div>
          </div>

          {/* Error Message */}
          {errorMsg && (
            <motion.div initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }} className="p-4 rounded-xl bg-red-900/40 border border-red-700">
              <p className="text-sm text-red-200"><strong>Error:</strong> {errorMsg}</p>
            </motion.div>
          )}

          {/* Single image intermediate results */}
          {!isPatientLevel && result && (
            <div className="space-y-6">
              <QualityGateAlert qualityScore={result.quality_score} passed={result.passed_gate} />
              {result.passed_gate && (
                <PreprocessingPanel originalB64={result.original_b64} preprocessedB64={result.preprocessed_b64} />
              )}
            </div>
          )}

          {/* Patient-Level intermediate results */}
          {isPatientLevel && result && (
            <div className="space-y-6">
              {result.od && (
                <div className="glass-card p-4">
                  <h4 className="text-xs font-bold text-medical-subtle uppercase mb-3">Right Eye (OD) Preprocessing</h4>
                  <QualityGateAlert qualityScore={result.od.quality_score} passed={result.od.passed_gate} />
                  {result.od.passed_gate && (
                    <div className="mt-3">
                      <PreprocessingPanel originalB64={result.od.original_b64} preprocessedB64={result.od.preprocessed_b64} />
                    </div>
                  )}
                </div>
              )}
              {result.os && (
                <div className="glass-card p-4">
                  <h4 className="text-xs font-bold text-medical-subtle uppercase mb-3">Left Eye (OS) Preprocessing</h4>
                  <QualityGateAlert qualityScore={result.os.quality_score} passed={result.os.passed_gate} />
                  {result.os.passed_gate && (
                    <div className="mt-3">
                      <PreprocessingPanel originalB64={result.os.original_b64} preprocessedB64={result.os.preprocessed_b64} />
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Right Column: Results & Explainability */}
        <div className="lg:col-span-7 space-y-6 relative">
          {!result && status === 'idle' && (
            <div className="absolute inset-0 flex items-center justify-center border-2 border-dashed border-medical-border rounded-2xl">
              <p className="text-medical-muted text-sm px-6 text-center">
                Upload images and run analysis to view detailed clinical metrics, Glaucoma probability, and Grad-CAM visualizations.
              </p>
            </div>
          )}

          {result && !isPatientLevel && result.passed_gate && (
            <motion.div initial="hidden" animate="visible" variants={{ stagger: { staggerChildren: 0.1 } }} className="space-y-6">
              <ResultsDashboard result={result} />
              <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
                <CDRMetricsCard cdr={result.cdr} contourOverlayB64={result.contour_overlay_b64} />
                <UncertaintyBar uncertainty={result.uncertainty} />
              </div>
              <GradCAMViewer gradcam={result.gradcam} />
            </motion.div>
          )}

          {result && isPatientLevel && result.passed_gate && (
            <motion.div initial="hidden" animate="visible" variants={{ stagger: { staggerChildren: 0.1 } }} className="space-y-6">
              <ResultsDashboard result={{
                classification: result.final_classification,
                xgb_probability: result.od?.xgb_probability ? (result.od.xgb_probability + result.os.xgb_probability)/2 : 0,
                mlp_probability: result.od?.mlp_probability ? (result.od.mlp_probability + result.os.mlp_probability)/2 : 0,
                ensemble_probability: result.aggregated_probability,
                classifier: result.od?.classifier || 'ensemble'
              }} />
              
              <div className="glass-card p-5">
                <h3 className="text-sm font-semibold text-white mb-4">Patient-Level Analysis (OD + OS Aggregation)</h3>
                <p className="text-xs text-medical-muted mb-6">Final Soft-Voting Mean Probability: {result.aggregated_probability.toFixed(4)}</p>
                
                <div className="space-y-10">
                  {/* Right Eye (OD) */}
                  {result.od && result.od.passed_gate && (
                    <div className="bg-medical-card/30 border border-medical-border rounded-xl p-5 space-y-5">
                      <div className="flex items-center gap-2 mb-2">
                        <span className="w-2 h-2 rounded-full bg-accent"></span>
                        <h4 className="text-base font-bold text-accent uppercase tracking-widest">Right Eye (OD)</h4>
                      </div>
                      
                      <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
                        <CDRMetricsCard cdr={result.od.cdr} contourOverlayB64={result.od.contour_overlay_b64} />
                        <UncertaintyBar uncertainty={result.od.uncertainty} />
                      </div>
                      
                      <div className="w-full">
                        <GradCAMViewer gradcam={result.od.gradcam} />
                      </div>
                    </div>
                  )}

                  {/* Left Eye (OS) */}
                  {result.os && result.os.passed_gate && (
                    <div className="bg-medical-card/30 border border-medical-border rounded-xl p-5 space-y-5">
                      <div className="flex items-center gap-2 mb-2">
                        <span className="w-2 h-2 rounded-full bg-blue-400"></span>
                        <h4 className="text-base font-bold text-blue-400 uppercase tracking-widest">Left Eye (OS)</h4>
                      </div>
                      
                      <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
                        <CDRMetricsCard cdr={result.os.cdr} contourOverlayB64={result.os.contour_overlay_b64} />
                        <UncertaintyBar uncertainty={result.os.uncertainty} />
                      </div>
                      
                      <div className="w-full">
                        <GradCAMViewer gradcam={result.os.gradcam} />
                      </div>
                    </div>
                  )}
                </div>
              </div>
            </motion.div>
          )}
        </div>
      </div>
    </motion.div>
  );
}
