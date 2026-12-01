import type { PredictionResponse, ModelInfo } from '../types';

const API_BASE = ''; // Uses relative path (handled by Vite proxy in dev or Flask in prod)

async function fetchWithLocalFallback(path: string, init?: RequestInit): Promise<Response> {
  try {
    return await fetch(`${API_BASE}${path}`, init);
  } catch (err) {
    const isLocalHost =
      typeof window !== 'undefined' &&
      ['localhost', '127.0.0.1'].includes(window.location.hostname);
    if (isLocalHost) {
      return await fetch(`http://127.0.0.1:5000${path}`, init);
    }
    throw err;
  }
}

export async function classifyImage(file: File): Promise<PredictionResponse> {
  const formData = new FormData();
  formData.append('file', file);

  const startTime = performance.now();
  const res = await fetchWithLocalFallback('/predict', {
    method: 'POST',
    body: formData,
  });

  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.error || `Server error: ${res.statusText}`);
  }

  const data: PredictionResponse = await res.json();
  data.inference_time_ms = Math.round(performance.now() - startTime);
  if (!data.prediksi) {
    data.prediksi = data.is_rapi ? 'rapi' : 'berantakan';
  }
  return data;
}

export async function fetchModelInfo(): Promise<ModelInfo> {
  const res = await fetchWithLocalFallback('/api/info');

  if (!res.ok) {
    throw new Error('Gagal memuat metadata model');
  }

  return res.json();
}

export async function launchCamoApp(): Promise<{ success: boolean; message?: string; error?: string }> {
  const res = await fetchWithLocalFallback('/api/launch-camo', { method: 'POST' });
  return res.json();
}
