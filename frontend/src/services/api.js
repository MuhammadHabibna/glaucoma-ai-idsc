// API client for GlaucomaAI backend
import axios from 'axios';

const API_BASE = import.meta.env.VITE_API_URL || 'https://muhammadhabibna-glaucoma-api-idsc.hf.space';

const api = axios.create({
  baseURL: API_BASE,
  timeout: 120000, // 2 min for heavy ML inference
});

/**
 * Single eye prediction
 * @param {File}   imageFile   - uploaded image file
 * @param {string} classifier  - 'ensemble' | 'xgboost' | 'mlp'
 */
export async function predictSingle(imageFile, classifier = 'ensemble') {
  const form = new FormData();
  form.append('file', imageFile);
  form.append('classifier', classifier);
  const res = await api.post('/api/predict/single', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
  return res.data;
}

/**
 * Patient-level prediction (both eyes)
 * @param {File}   odFile      - right eye image
 * @param {File}   osFile      - left eye image
 * @param {string} classifier
 */
export async function predictPatient(odFile, osFile, classifier = 'ensemble') {
  const form = new FormData();
  form.append('od_file', odFile);
  form.append('os_file', osFile);
  form.append('classifier', classifier);
  const res = await api.post('/api/predict/patient', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
  return res.data;
}

/**
 * Get model evaluation metrics
 */
export async function getMetrics() {
  const res = await api.get('/api/metrics');
  return res.data;
}

/**
 * Health check
 */
export async function healthCheck() {
  const res = await api.get('/api/health');
  return res.data;
}
