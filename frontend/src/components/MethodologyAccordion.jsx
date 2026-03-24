import React from 'react';
import { motion } from 'framer-motion';

const STAGES = [
  {
    title: '1. Quality Gate Filter',
    description: 'Berdasarkan pipeline pra-pemrosesan, gambar dievaluasi ketajamannya menggunakan teknik Laplacian Variance. Hanya gambar retina yang memenuhi ambang batas (Quality Score >= 3.0) yang akan diteruskan, membuang gambar buram untuk mencegah misdiagnosis.',
    icon: '🔍',
  },
  {
    title: '2. CNN Feature Extraction',
    description: 'Tahap ini memproses gambar melalui transformasi kompleks (Resize 380x380, ImageNet Normalization). Selanjutnya, gambar diproses menggunakan arsitektur EfficientNet-B4 pre-trained yang telah dimodifikasi (tanpa layer classifier). Hal ini memungkinkan ekstraksi embedding visual semantik berukuran tinggi (1792-dimensi) yang mendeteksi pola mikroskopis penyakit.',
    icon: '🧠',
  },
  {
    title: '3. Clinical Feature Engineering',
    description: 'Sistem menggunakan teknik Computer Vision (Operasi Morfologi dan Lab Color Space Thresholding) untuk melakukan segmentasi Optic Disc (area terang saraf) dan Optic Cup secara otomatis. Metrik medis krusial seperti Cup-to-Disc Ratio (Vertical, Horizontal, Area, dan Mean) kemudian diekstraksi ke dalam vektor 4-dimensi, layaknya proses diagnosa dokter spesialis.',
    icon: '👁️',
  },
  {
    title: '4. Hybrid Ensemble Classification',
    description: 'Fitur visual CNN, fitur medis CDR, dan Quality Score disatukan (fused) menjadi vektor 1797-dimensi tunggal. Sistem menggunakan dua classifier: XGBoost (berbasis pohon keputusan) dan MLP Neural Network. Prediksi akhir adalah 50/50 Soft-Voting Ensemble, memberikan ketangguhan ekstra terhadap variasi sampel data.',
    icon: '⚖️',
  },
  {
    title: '5. Uncertainty & Explainability',
    description: 'Reliabilitas prediksi diukur dengan Monte Carlo Dropout secara dinamis di inference time (1000 forward passes). Jika variansi (ketidakpastian) melebihi threshold, sistem memberikan peringatan Ambigu. Analisis kemudian diselesaikan dengan Grad-CAM heatmap overlay dari EfficientNet yang menampilkan lokalisasi piksel spesifik penyebab diagnosis Glaucoma.',
    icon: '📊',
  },
];

export default function MethodologyAccordion() {
  const [openIndex, setOpenIndex] = React.useState(0);

  return (
    <div className="glass-card p-5 space-y-4">
      <div className="flex items-center gap-2 mb-4">
        <div className="w-1 h-5 rounded-full bg-purple-500" />
        <h3 className="text-sm font-semibold text-medical-text">Hybrid Architecture Methodology</h3>
      </div>

      <div className="space-y-2">
        {STAGES.map((stage, i) => {
          const isOpen = openIndex === i;
          return (
            <div key={i} className="border border-medical-border rounded-xl overflow-hidden bg-medical-card/30">
              <button
                onClick={() => setOpenIndex(isOpen ? -1 : i)}
                className="w-full text-left px-4 py-3 flex items-center gap-3 hover:bg-medical-border/30 transition-colors"
              >
                <div className="w-8 h-8 rounded-full bg-medical-bg flex items-center justify-center border border-medical-border shadow-inner text-sm">
                  {stage.icon}
                </div>
                <span className="font-medium text-sm text-medical-text">{stage.title}</span>
                <span className="ml-auto text-medical-muted">
                  <svg className={`w-4 h-4 transition-transform duration-300 ${isOpen ? 'rotate-180' : ''}`} fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
                  </svg>
                </span>
              </button>
              
              <motion.div
                initial={false}
                animate={{ height: isOpen ? 'auto' : 0, opacity: isOpen ? 1 : 0 }}
                transition={{ duration: 0.3 }}
                className="overflow-hidden"
              >
                <div className="px-4 pb-4 pt-1 ml-11 border-l-2 border-medical-border/50 pl-4 mt-2 mb-2 text-xs text-medical-muted leading-relaxed">
                  {stage.description}
                </div>
              </motion.div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
