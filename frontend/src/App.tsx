import { useState, useEffect } from 'react';
import { Header } from './components/Header';
import { UploadZone } from './components/UploadZone';
import { CameraZone } from './components/CameraZone';
import { Esp32Zone } from './components/Esp32Zone';
import { ResultCard } from './components/ResultCard';
import { HistoryStrip } from './components/HistoryStrip';
import type { AppMode, PredictionResponse, HistoryItem, ModelInfo } from './types';
import { classifyImage, fetchModelInfo } from './services/api';
import { playAlertAudio } from './services/sound';
import { CheckCircle2, AlertCircle, Info } from 'lucide-react';

interface Toast {
  id: string;
  message: string;
  type: 'success' | 'error' | 'info';
}

const HISTORY_STORAGE_KEY = 'shoesense_history_v1';

function loadSavedHistory(): HistoryItem[] {
  try {
    const raw = localStorage.getItem(HISTORY_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function App() {
  const [currentMode, setCurrentMode] = useState<AppMode>('image');
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [currentResult, setCurrentResult] = useState<PredictionResponse | null>(null);
  const [currentImageUrl, setCurrentImageUrl] = useState<string | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>(() => loadSavedHistory());
  const [activeHistoryId, setActiveHistoryId] = useState<string | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [toasts, setToasts] = useState<Toast[]>([]);

  // Simpan riwayat ke localStorage agar tidak hilang
  useEffect(() => {
    try {
      localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(history));
    } catch {
      // Abaikan jika localStorage penuh / diblokir
    }
  }, [history]);

  const showToast = (message: string, type: 'success' | 'error' | 'info' = 'info') => {
    const id = `${Date.now()}-${Math.random()}`;
    setToasts((prev) => [...prev, { id, message, type }]);
    setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 3000);
  };

  // Fetch model metadata on mount
  useEffect(() => {
    fetchModelInfo()
      .then((info) => {
        setModelInfo(info);
      })
      .catch(() => {
        // Fallback default info
        setModelInfo({
          nama_model: 'Regularized Weighted Soft Voting Ensemble (SVM:2, ET:2, GB:1.5, LR:1)',
          akurasi: 0.8931,
          roc_auc: 0.9395,
          threshold: 0.48,
          total_fitur: 43,
          fitur_cols: [],
          kategori_fitur: { illumination: 3, glcm: 9, edge: 4, hog: 11, hough: 4, shape: 6, sift: 6 },
        });
      });
  }, []);

  const handleFileSelected = (file: File) => {
    setSelectedFile(file);
    showToast(`Foto '${file.name}' siap diklasifikasikan.`, 'info');
  };

  // Klasifikasi dari file foto (Upload Mode)
  const handleTriggerClassifyImage = async () => {
    if (!selectedFile) return;
    setIsLoading(true);

    try {
      const res = await classifyImage(selectedFile);
      setCurrentResult(res);

      const objectUrl = URL.createObjectURL(selectedFile);
      const imgUrl = res.image_b64 ? `data:image/jpeg;base64,${res.image_b64}` : objectUrl;
      setCurrentImageUrl(imgUrl);

      const newHistoryItem: HistoryItem = {
        id: `${Date.now()}-${Math.random()}`,
        timestamp: new Date().toLocaleTimeString('id-ID', { hour: '2-digit', minute: '2-digit' }),
        fileName: selectedFile.name,
        mode: 'image',
        imageUrl: imgUrl,
        result: res,
      };

      setHistory((prev) => [newHistoryItem, ...prev.slice(0, 9)]);
      setActiveHistoryId(newHistoryItem.id);
      showToast('Klasifikasi citra sepatu berhasil diselesaikan!', 'success');

      // Putar notifikasi suara jika penataan terdeteksi tidak rapi (berantakan)
      if (!res.is_rapi) {
        playAlertAudio();
      }
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Gagal menghubungi server klasifikasi';
      showToast(msg, 'error');
    } finally {
      setIsLoading(false);
    }
  };

  // Klasifikasi dari frame Live Kamera
  const handleCameraFrameCapture = async (file: File) => {
    setIsLoading(true);
    try {
      const res = await classifyImage(file);
      setCurrentResult(res);

      const objectUrl = URL.createObjectURL(file);
      const imgUrl = res.image_b64 ? `data:image/jpeg;base64,${res.image_b64}` : objectUrl;
      setCurrentImageUrl(imgUrl);

      const newHistoryItem: HistoryItem = {
        id: `${Date.now()}-${Math.random()}`,
        timestamp: new Date().toLocaleTimeString('id-ID', { hour: '2-digit', minute: '2-digit' }),
        fileName: `Live Kamera (${new Date().toLocaleTimeString('id-ID')})`,
        mode: 'camera',
        imageUrl: imgUrl,
        result: res,
      };

      setHistory((prev) => [newHistoryItem, ...prev.slice(0, 9)]);
      setActiveHistoryId(newHistoryItem.id);
      showToast(
        res.is_rapi ? 'Penataan sepatu terdeteksi RAPI!' : 'Penataan sepatu terdeteksi BERANTAKAN!',
        res.is_rapi ? 'success' : 'error'
      );
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Gagal menghubungi server klasifikasi';
      showToast(msg, 'error');
    } finally {
      setIsLoading(false);
    }
  };

  // Hasil klasifikasi dari ESP32-CAM
  const handleEsp32PredictionResult = (res: PredictionResponse, esp32Url: string) => {
    setCurrentResult(res);

    const displayImgUrl = res.captured_image_b64
      ? `data:image/jpeg;base64,${res.captured_image_b64}`
      : res.image_b64
      ? `data:image/jpeg;base64,${res.image_b64}`
      : null;
    setCurrentImageUrl(displayImgUrl);

    const thumbImgUrl = res.image_b64
      ? `data:image/jpeg;base64,${res.image_b64}`
      : displayImgUrl || undefined;

    // Hindari menyimpan base64 resolusi penuh di localStorage riwayat
    const { captured_image_b64: _omitFullImg, ...compactResult } = res;

    const newHistoryItem: HistoryItem = {
      id: `${Date.now()}-${Math.random()}`,
      timestamp: new Date().toLocaleTimeString('id-ID', { hour: '2-digit', minute: '2-digit' }),
      fileName: `ESP32 (${res.device_id || esp32Url.replace(/^https?:\/\//, '')})`,
      mode: 'esp32',
      imageUrl: thumbImgUrl,
      result: compactResult,
    };

    setHistory((prev) => [newHistoryItem, ...prev.slice(0, 9)]);
    setActiveHistoryId(newHistoryItem.id);

    const ledNote = res.led_sync?.enabled
      ? res.led_sync.sent
        ? ` • LED ESP32: ${String(res.led_sync.state).toUpperCase()}`
        : ' • Gagal kirim sinyal LED'
      : '';

    showToast(
      `${res.is_rapi ? 'Penataan sepatu RAPI' : 'Penataan sepatu BERANTAKAN'}${ledNote}`,
      res.is_rapi ? 'success' : 'error'
    );

    if (!res.is_rapi) {
      playAlertAudio();
    }
  };

  const handleClearInput = () => {
    setSelectedFile(null);
  };

  const handleResetAll = () => {
    setSelectedFile(null);
    setCurrentResult(null);
    setCurrentImageUrl(null);
    setActiveHistoryId(null);
    showToast('Tampilan input dan hasil telah direset.', 'info');
  };

  const handleSelectHistoryItem = (item: HistoryItem) => {
    setActiveHistoryId(item.id);
    setCurrentResult(item.result);
    setCurrentImageUrl(item.imageUrl || (item.result.image_b64 ? `data:image/jpeg;base64,${item.result.image_b64}` : null));
  };

  const handleClearHistory = () => {
    setHistory([]);
    setActiveHistoryId(null);
    showToast('Riwayat sesi klasifikasi dibersihkan.', 'info');
  };

  return (
    <div className="w-full max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4 sm:py-6 flex-1 flex flex-col gap-5 min-h-screen">
      {/* Toast Notification Container */}
      <div className="fixed top-5 right-5 z-50 flex flex-col gap-2 pointer-events-none">
        {toasts.map((t) => (
          <div
            key={t.id}
            className={`pointer-events-auto flex items-center gap-2.5 px-4 py-3 rounded-xl shadow-lg text-xs sm:text-sm font-medium transition-all ${
              t.type === 'success'
                ? 'bg-gradient-to-r from-emerald-600 to-teal-600 text-white'
                : t.type === 'error'
                ? 'bg-gradient-to-r from-rose-600 to-red-600 text-white'
                : 'bg-gradient-to-r from-emerald-900 to-emerald-800 text-emerald-50'
            }`}
          >
            {t.type === 'success' ? (
              <CheckCircle2 className="w-4 h-4 shrink-0" />
            ) : t.type === 'error' ? (
              <AlertCircle className="w-4 h-4 shrink-0" />
            ) : (
              <Info className="w-4 h-4 shrink-0" />
            )}
            <span>{t.message}</span>
          </div>
        ))}
      </div>

      {/* 1. Header (Mode Switcher: Foto vs Live Kamera) */}
      <Header
        currentMode={currentMode}
        onSwitchMode={setCurrentMode}
        accuracy={modelInfo?.akurasi ?? 0.8931}
      />

      {/* 2 & 3. Main Workspace: 2 Column Grid */}
      <main className="grid grid-cols-1 lg:grid-cols-12 gap-5 flex-1 items-stretch">
        {/* Panel Kiri: Area Input (Col 6) */}
        <div className="lg:col-span-6 flex flex-col">
          {currentMode === 'image' ? (
            <UploadZone
              onFileSelected={handleFileSelected}
              isLoading={isLoading}
              selectedFile={selectedFile}
              onClear={handleClearInput}
              onTriggerClassify={handleTriggerClassifyImage}
            />
          ) : currentMode === 'camera' ? (
            <CameraZone
              onCaptureFrame={handleCameraFrameCapture}
              isLoading={isLoading}
              showToast={showToast}
              latestResult={currentResult}
            />
          ) : (
            <Esp32Zone
              isLoading={isLoading}
              onStartLoading={() => setIsLoading(true)}
              onStopLoading={() => setIsLoading(false)}
              onPredictionResult={handleEsp32PredictionResult}
              showToast={showToast}
              latestResult={currentResult}
            />
          )}
        </div>

        {/* Panel Kanan: Hasil Klasifikasi (Col 6) */}
        <div className="lg:col-span-6 flex flex-col">
          <ResultCard
            result={currentResult}
            isLoading={isLoading}
            onReset={handleResetAll}
            imageUrl={currentImageUrl}
          />
        </div>
      </main>

      {/* 4. Riwayat Klasifikasi Terbaru */}
      <HistoryStrip
        items={history}
        activeId={activeHistoryId}
        onSelectItem={handleSelectHistoryItem}
        onClearHistory={handleClearHistory}
      />
    </div>
  );
}

export default App;
