"""
================================================================================
KLASIFIKASI CITRA PENATAAN SEPATU MENGGUNAKAN CAMO STUDIO (KAMERA HP)
METODE: WEIGHTED SOFT VOTING ENSEMBLE (24 FITUR HANDCRAFTED: WARNA, TEKSTUR, TEPI, BENTUK)
FITUR: LIVE REAL-TIME PROBABILITY + TEMPORAL SMOOTHING + NOTIFIKASI AUDIO ELEVENLABS
================================================================================
Aplikasi ini membaca stream langsung dari kamera HP melalui Camo Studio (Virtual Camera)
dengan sistem multithreading berkecepatan tinggi:
1. Video Preview Full 60 FPS (tanpa lag / patah-patah).
2. Live Tracking Probabilitas: Terus menghitung persentase secara real-time.
3. Temporal Smoothing (EMA): Menstabilkan fluktuasi noise sensor kamera agar
   angka akurasi tidak loncat-loncat saat objek diam.
4. Notifikasi Audio Otomatis (ElevenLabs): Memutar suara notifikasi jika penataan
   sepatu terdeteksi TIDAK RAPI selama rentang waktu tertentu (default: 5 detik).
5. Durasi Pemicu Fleksibel: Rentang waktu dapat diatur secara live via tombol [+/-]
   maupun parameter command-line (--durasi).
6. Snapshot Kunci [SPACE]: Menjepret, membekukan hasil, dan menyimpan foto.

Kontrol Keyboard:
- [SPACE] : Kunci Hasil Jepretan (Freeze) / Buka Kembali Live Feed (Resume)
- [TAB]   : Beralih ke nomor indeks kamera lain (Camo Studio / Webcam)
- [+] / [=] : Menambah rentang waktu deteksi tidak rapi (+1 detik)
- [-] / [_] : Mengurangi rentang waktu deteksi tidak rapi (-1 detik, min 1 detik)
- [M]     : Toggle Mute / Unmute audio alarm notifikasi
- [T]     : Tes pemutaran suara notifikasi alarm langsung
- [Q/ESC] : Keluar dari aplikasi
================================================================================
"""

import os
import sys
import time
import threading
import argparse
import cv2
import joblib
import numpy as np
import soundfile as sf
import sounddevice as sd
from datetime import datetime
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops

# Path default file audio notifikasi
DEFAULT_AUDIO_FILENAME = 'ElevenLabs_2026-11-30T16_04_28_Mona - Storyteller_pvc_s50_sim75_v4.mp3'

# ==============================================================================
# 1. MEMUAT BUNDLE MODEL WEIGHTED SOFT VOTING
# ==============================================================================
def load_extratrees_bundle(bundle_path='model_terbaik_penataan_sepatu.pkl'):
    if not os.path.exists(bundle_path):
        if os.path.exists('model_extratrees_penataan_sepatu.pkl'):
            bundle_path = 'model_extratrees_penataan_sepatu.pkl'
        else:
            print(f"[!] Error: File '{bundle_path}' tidak ditemukan.")
            sys.exit(1)
        
    print(f"[+] Memuat model klasifikasi dari '{bundle_path}'...")
    bundle = joblib.load(bundle_path)
    meta = bundle.get('metadata', {})
    name = meta.get('nama_model', bundle.get('method_name', 'Weighted Soft Voting (SVM:2, ET:2, GB:1)'))
    acc = bundle.get('accuracy', bundle.get('accuracy_cv', 0.9783))
    auc = bundle.get('roc_auc', 0.9976)
    cols = bundle.get('fitur_cols', [])
    th = bundle.get('optimal_threshold', 0.44)
    print(f"[+] Metode Aktif : {name}")
    print(f"[+] Total Fitur  : {len(cols)} Fitur Handcrafted (9 Warna RGB, 5 GLCM CLAHE, 4 Tepi, 6 Bentuk)")
    print(f"[+] Akurasi CV   : {acc:.2%} | ROC AUC: {auc:.4f} | Threshold: {th:.2f}")
    return bundle

# ==============================================================================
# 2. EKSTRAKSI 24 FITUR HANDCRAFTED (WARNA, TEKSTUR GLCM, TEPI, BENTUK)
#    (100% SAMA PERSIS DENGAN PIPELINE TRAINING DI klasifikasi.ipynb)
# ==============================================================================
def extract_24_features(img_bgr, fitur_cols=None, kmeans_bovw=None):
    # Standardisasi resolusi input menjadi 512x512 piksel (konsisten dengan dataset training)
    img_512 = cv2.resize(img_bgr, (512, 512))
    img_rgb = cv2.cvtColor(img_512, cv2.COLOR_BGR2RGB)
    img_gray = cv2.cvtColor(img_512, cv2.COLOR_BGR2GRAY)
    img_res = cv2.resize(img_gray, (256, 256))
    
    # 1. 9 Fitur RGB (Mean, Std, Skewness)
    r, g, b = img_rgb[:, :, 0], img_rgb[:, :, 1], img_rgb[:, :, 2]
    fitur_dict = {
        'mean_r': float(np.mean(r)), 'mean_g': float(np.mean(g)), 'mean_b': float(np.mean(b)),
        'std_r': float(np.std(r)), 'std_g': float(np.std(g)), 'std_b': float(np.std(b)),
        'skew_r': float(skew(r.ravel())), 'skew_g': float(skew(g.ravel())), 'skew_b': float(skew(b.ravel()))
    }
    
    # 2. 5 Fitur Tekstur GLCM CLAHE (256x256)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(img_res)
    glcm = graycomatrix(img_clahe, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    fitur_dict['glcm_contrast'] = float(graycoprops(glcm, 'contrast')[0, 0])
    p_norm = glcm / (np.sum(glcm) + 1e-15)
    fitur_dict['glcm_entropy'] = float(-np.sum(p_norm * np.log2(p_norm + 1e-15)))
    fitur_dict['glcm_correlation'] = float(graycoprops(glcm, 'correlation')[0, 0])
    fitur_dict['glcm_energy'] = float(graycoprops(glcm, 'energy')[0, 0])
    fitur_dict['glcm_homogeneity'] = float(graycoprops(glcm, 'homogeneity')[0, 0])
    
    # 3. 4 Fitur Tepi Struktural (Canny, Sobel, Laplacian)
    canny = cv2.Canny(img_clahe, 50, 150)
    fitur_dict['edge_density'] = float(np.mean(canny > 0))
    sobelx = cv2.Sobel(img_clahe, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img_clahe, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(sobelx**2 + sobely**2)
    fitur_dict['sobel_mean'] = float(np.mean(sobel_mag))
    fitur_dict['sobel_std'] = float(np.std(sobel_mag))
    laplacian = cv2.Laplacian(img_clahe, cv2.CV_64F)
    fitur_dict['laplacian_var'] = float(np.var(laplacian))
    
    # 4. 6 Fitur Shape Kontur & Hu Moments
    contours, _ = cv2.findContours(canny, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fitur_dict['num_contours'] = len(contours)
    areas = [cv2.contourArea(c) for c in contours if cv2.contourArea(c) > 10]
    fitur_dict['contour_area_mean'] = float(np.mean(areas)) if len(areas) > 0 else 0.0
    fitur_dict['contour_area_std'] = float(np.std(areas)) if len(areas) > 0 else 0.0
    solidities = [cv2.contourArea(c)/cv2.contourArea(cv2.convexHull(c)) for c in contours if cv2.contourArea(c) > 20 and cv2.contourArea(cv2.convexHull(c)) > 0]
    fitur_dict['contour_solidity'] = float(np.mean(solidities)) if len(solidities) > 0 else 0.0
    hu = cv2.HuMoments(cv2.moments(canny)).flatten()
    fitur_dict['hu_moment_1'] = float(-np.sign(hu[0]) * np.log10(abs(hu[0]) + 1e-15))
    fitur_dict['hu_moment_2'] = float(-np.sign(hu[1]) * np.log10(abs(hu[1]) + 1e-15))
    
    if fitur_cols is not None:
        x_vec = np.array([[fitur_dict[c] for c in fitur_cols]])
    else:
        x_vec = np.array([list(fitur_dict.values())])
    return x_vec, fitur_dict

# Alias kompatibilitas
extract_48_features = extract_24_features

# ==============================================================================
# 3. DETEKSI KAMERA SISTEM
# ==============================================================================
def find_available_cameras():
    cams = []
    for idx in range(6):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cams.append((idx, w, h))
            cap.release()
    return cams

# ==============================================================================
# 4. ENGINE NOTIFIKASI AUDIO (ELEVENLABS VOICE ALERT)
# ==============================================================================
class AudioAlarmNotifier:
    """
    Pengelola pemutaran audio notifikasi berbasis background thread non-blocking.
    Mendukung kontrol mute, status pemutaran, dan pencegahan overlap audio.
    """
    def __init__(self, audio_path=None):
        if audio_path is None or not os.path.exists(audio_path):
            base_dir = os.path.dirname(os.path.abspath(__file__))
            candidate = os.path.join(base_dir, DEFAULT_AUDIO_FILENAME)
            if os.path.exists(candidate):
                audio_path = candidate
            else:
                audio_path = DEFAULT_AUDIO_FILENAME

        self.audio_path = audio_path
        self.data = None
        self.fs = 44100
        self.duration = 0.0
        self.is_loaded = False
        self.is_playing = False
        self.is_muted = False
        self._lock = threading.Lock()
        self.load_audio()

    def load_audio(self):
        try:
            if os.path.exists(self.audio_path):
                self.data, self.fs = sf.read(self.audio_path)
                self.duration = len(self.data) / float(self.fs)
                self.is_loaded = True
                print(f"[+] Audio Notifikasi Berhasil Dimuat: '{os.path.basename(self.audio_path)}' ({self.duration:.2f} detik)")
            else:
                print(f"[!] Warning: File audio notifikasi tidak ditemukan di '{self.audio_path}'")
        except Exception as e:
            print(f"[!] Gagal memuat file audio: {e}")

    def play_async(self):
        """Memutar audio notifikasi secara asynchronous di thread terpisah."""
        if self.is_muted or not self.is_loaded:
            return False
        with self._lock:
            if self.is_playing:
                return False
            self.is_playing = True

        def _worker():
            try:
                sd.play(self.data, self.fs)
                sd.wait()
            except Exception as e:
                print(f"[!] Error saat pemutaran audio: {e}")
            finally:
                with self._lock:
                    self.is_playing = False

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        return True

    def stop(self):
        """Menghentikan pemutaran audio segera."""
        try:
            sd.stop()
        except Exception:
            pass
        with self._lock:
            self.is_playing = False

    def toggle_mute(self):
        self.is_muted = not self.is_muted
        if self.is_muted:
            self.stop()
        return self.is_muted


# ==============================================================================
# 5. APLIKASI UTAMA LIVE TRACKING, AUDIO ALARM & SNAPSHOT
# ==============================================================================
def run_camo_app(default_cam_idx=None, initial_alarm_duration=5.0, audio_path=None):
    os.makedirs('tangkapan_kamera', exist_ok=True)
    bundle = load_extratrees_bundle()
    
    model = bundle['model']
    scaler = bundle['scaler']
    fitur_cols = bundle['fitur_cols']
    optimal_th = float(bundle.get('optimal_threshold', 0.44))
    
    # Inisialisasi engine notifikasi audio ElevenLabs
    audio_notifier = AudioAlarmNotifier(audio_path)
    alarm_duration_sec = max(1.0, float(initial_alarm_duration))
    min_duration = 1.0
    max_duration = 60.0
    
    # State tracking durasi tidak rapi
    tidak_rapi_start_time = None
    alarm_triggered = False
    last_alarm_time = 0.0
    repeat_cooldown = 2.5 # Jeda (detik) sebelum memutar ulang suara jika masih tetap tidak rapi
    
    print("\n[+] Mendeteksi kamera pada sistem...")
    available_cams = find_available_cameras()
    if not available_cams:
        print("[!] Tidak ada kamera yang terdeteksi! Pastikan Camo Studio sudah terhubung.")
        return
        
    print("[+] Daftar Kamera Tersedia:")
    camo_candidate = 0
    for idx, w, h in available_cams:
        label = "Camo Studio (HD)" if (w >= 1280 or h >= 720) else "Kamera Standar"
        print(f"    - Index [{idx}] : {w}x{h} ({label})")
        if w >= 1280 and default_cam_idx is None:
            camo_candidate = idx
            
    if default_cam_idx is not None:
        cam_idx = default_cam_idx
    else:
        cam_idx = camo_candidate
        
    print(f"\n[+] Membuka kamera Index [{cam_idx}] (Camo Studio)...")
    cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    if not cap.isOpened():
        print(f"[!] GAGAL membuka kamera Index {cam_idx}. Beralih ke index 0...")
        cam_idx = 0
        cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print("[!] Gagal membuka kamera. Periksa koneksi Camo Studio.")
            return

    win_name = "Klasifikasi Penataan Sepatu - Camo Studio (Live + Audio Alarm)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1080, 720)
    
    # --------------------------------------------------------------------------
    # THREADING BACKGROUND WORKER UNTUK PREDIKSI REAL-TIME TANPA LAG
    # --------------------------------------------------------------------------
    lock = threading.Lock()
    latest_frame = None
    is_running = True
    
    # Status Live Sharing Variables
    live_raw_prob_rapi = 0.5
    live_smooth_prob_rapi = 0.5
    live_latency = 0.0
    alpha_smoothing = 0.35 # Bobot Exponential Moving Average (Peredam Noise Sensor)
    
    def live_predictor_worker():
        nonlocal live_raw_prob_rapi, live_smooth_prob_rapi, live_latency
        while is_running:
            frame_to_process = None
            with lock:
                if latest_frame is not None:
                    frame_to_process = latest_frame.copy()
                    
            if frame_to_process is not None:
                t0 = time.time()
                try:
                    # Ekstraksi 24 Fitur Handcrafted (Warna, Tekstur GLCM, Tepi, Bentuk)
                    x_vec, _ = extract_24_features(frame_to_process, fitur_cols)
                    x_scaled = scaler.transform(x_vec)
                    raw_prob = model.predict_proba(x_scaled)[0, 1]
                    dur = time.time() - t0
                    
                    with lock:
                        live_raw_prob_rapi = raw_prob
                        # Exponential Moving Average: menstabilkan fluktuasi pencahayaan kamera
                        live_smooth_prob_rapi = (alpha_smoothing * raw_prob) + ((1.0 - alpha_smoothing) * live_smooth_prob_rapi)
                        live_latency = dur
                except Exception as e:
                    if not hasattr(live_predictor_worker, '_has_printed_err'):
                        print(f"[!] Warning di live predictor: {e}")
                        live_predictor_worker._has_printed_err = True
                    
            time.sleep(0.08) # Interval komputasi kontinu (~10 prediksi per detik)

    pred_thread = threading.Thread(target=live_predictor_worker, daemon=True)
    pred_thread.start()
    
    # Variabel Snapshot [SPACE] & Tampilan Bersih [C]
    is_frozen = False
    is_clean_view = False
    frozen_frame = None
    frozen_header = ""
    frozen_detail = ""
    frozen_color = (0, 200, 0)
    
    print("\n" + "=" * 78)
    print(" 👟 SISTEM DETEKSI PENATAAN SEPATU LIVE AKTIF:")
    print("   - Persentase & Klasifikasi dihitung secara LIVE REAL-TIME.")
    print(f"   - Notifikasi Audio Otomatis : AKTIF (Ambang: {alarm_duration_sec:.1f} detik tidak rapi)")
    print("   - Tombol [C]       : Toggle Mode Layar Bersih (Clear View / Sembunyikan HUD)")
    print("   - Tombol [+] / [=] : Tambah rentang waktu pemicu alarm (+1 detik)")
    print("   - Tombol [-] / [_] : Kurangi rentang waktu pemicu alarm (-1 detik)")
    print("   - Tombol [M]       : Mute / Unmute notifikasi suara alarm")
    print("   - Tombol [T]       : Tes putar suara notifikasi sekarang")
    print("   - Tombol [SPACE]   : Kunci Jepretan (Freeze) & Simpan Foto")
    print("   - Tombol [TAB]     : Beralih ke kamera lain")
    print("   - Tombol [Q / ESC] : Keluar")
    print("=" * 78 + "\n")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue
            
        with lock:
            latest_frame = frame
            curr_smooth_prob = live_smooth_prob_rapi
            curr_raw_prob = live_raw_prob_rapi
            curr_latency = live_latency

        # Evaluasi Status Klasifikasi
        curr_is_rapi = curr_smooth_prob >= optimal_th
        now = time.time()
        
        # ----------------------------------------------------------------------
        # LOGIKA PERHITUNGAN DURASI TIDAK RAPI & PEMICU SUARA ALARM
        # ----------------------------------------------------------------------
        if not is_frozen:
            if not curr_is_rapi:
                # Kondisi: PENATAAN TIDAK RAPI (BERANTAKAN)
                if tidak_rapi_start_time is None:
                    tidak_rapi_start_time = now
                
                elapsed_tidak_rapi = now - tidak_rapi_start_time
                
                if elapsed_tidak_rapi >= alarm_duration_sec:
                    if not alarm_triggered:
                        alarm_triggered = True
                        last_alarm_time = now
                        played = audio_notifier.play_async()
                        if played:
                            print(f"\n[🚨 ALARM AUDIO] Sepatu terdeteksi TIDAK RAPI selama {elapsed_tidak_rapi:.1f}s (>= {alarm_duration_sec:.1f}s)!")
                            print(f"    Memutar suara notifikasi: '{os.path.basename(audio_notifier.audio_path)}'")
                    else:
                        # Jika kondisi berantakan terus berlanjut dan audio sebelumnya telah selesai + cooldown
                        if (not audio_notifier.is_playing) and (now - last_alarm_time >= (audio_notifier.duration + repeat_cooldown)):
                            last_alarm_time = now
                            audio_notifier.play_async()
                            print(f"[🚨 REMINDER] Sepatu masih TIDAK RAPI ({elapsed_tidak_rapi:.1f}s). Mengulang notifikasi...")
            else:
                # Kondisi: PENATAAN KEMBALI RAPI
                if tidak_rapi_start_time is not None:
                    if alarm_triggered:
                        print(f"\n[✅ NORMAL] Penataan sepatu kembali RAPI! Alarm notifikasi direset.")
                        audio_notifier.stop()
                    tidak_rapi_start_time = None
                    alarm_triggered = False

        # ----------------------------------------------------------------------
        # EVENT KEYBOARD CONTROLS
        # ----------------------------------------------------------------------
        key = cv2.waitKey(1) & 0xFF
        if key in [ord('q'), ord('Q'), 27]: # Q or ESC
            break
        elif key == 9: # TAB -> Ganti kamera
            cap.release()
            cam_idx = (cam_idx + 1) % len(available_cams)
            print(f"[+] Beralih ke Kamera Index [{cam_idx}]...")
            cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            continue
        elif key == 32: # SPACE -> Toggle Freeze / Snapshot
            is_frozen = not is_frozen
            if is_frozen:
                frozen_frame = frame.copy()
                snap_is_rapi = curr_smooth_prob >= optimal_th
                snap_conf = (curr_smooth_prob if snap_is_rapi else (1.0 - curr_smooth_prob)) * 100
                snap_label = "PENATAAN RAPI" if snap_is_rapi else "PENATAAN BERANTAKAN"
                frozen_color = (0, 220, 0) if snap_is_rapi else (0, 0, 240)
                
                frozen_header = f"📸 [HASIL DIKUNCI] {snap_label} ({snap_conf:.1f}%)"
                frozen_detail = f"Prob Rapi: {curr_smooth_prob:.1%} | Prob Berantakan: {(1-curr_smooth_prob):.1%} | Th: {optimal_th:.2f}"
                
                fname = f"tangkapan_kamera/jepret_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(fname, frozen_frame)
                print(f"[+] {frozen_header}")
                print(f"    Tersimpan ke: {fname}")
            else:
                print("[+] Mode Live Streaming dilanjutkan...")
        elif key in [ord('c'), ord('C')]: # Toggle Clear View (Layar Bersih)
            is_clean_view = not is_clean_view
            v_status = "LAYAR BERSIH (CLEAR VIEW - Tanpa HUD)" if is_clean_view else "LENGKAP (FULL HUD AKTIF)"
            print(f"[+] Tampilan Kamera: {v_status}")
        elif key in [ord('+'), ord('='), 171, 107]: # Tambah durasi (+1 detik)
            alarm_duration_sec = min(max_duration, alarm_duration_sec + 1.0)
            print(f"[+] Durasi Pemicu Alarm Ditambah: {alarm_duration_sec:.1f} detik")
        elif key in [ord('-'), ord('_'), 173, 109]: # Kurangi durasi (-1 detik)
            alarm_duration_sec = max(min_duration, alarm_duration_sec - 1.0)
            print(f"[-] Durasi Pemicu Alarm Dikurangi: {alarm_duration_sec:.1f} detik")
        elif key in [ord('m'), ord('M')]: # Toggle Mute
            is_muted = audio_notifier.toggle_mute()
            status_txt = "DIMATIKAN (MUTE)" if is_muted else "DIAKTIFKAN (UNMUTE)"
            print(f"[🔔] Status Notifikasi Suara: {status_txt}")
        elif key in [ord('t'), ord('T')]: # Tes Pemutaran Suara
            print(f"[🔊] Menguji coba pemutaran audio notifikasi: '{os.path.basename(audio_notifier.audio_path)}'...")
            audio_notifier.play_async()

        # ----------------------------------------------------------------------
        # RENDERING HUD PADA DISPLAY
        # ----------------------------------------------------------------------
        display_frame = frozen_frame.copy() if is_frozen else frame.copy()
        h, w, _ = display_frame.shape

        if not is_clean_view:
            # Banner Transparan Atas (HUD) - Tinggi 125 piksel
            hud_h = 125
            overlay = display_frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, hud_h), (14, 14, 18), -1)
            cv2.addWeighted(overlay, 0.85, display_frame, 0.15, 0, display_frame)
            
            if is_frozen:
                # Tampilan Saat Terkunci (Snapshot Mode)
                cv2.putText(display_frame, frozen_header, (20, 42), cv2.FONT_HERSHEY_DUPLEX, 1.05, frozen_color, 2)
                cv2.putText(display_frame, frozen_detail, (22, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 230, 230), 1)
                cv2.putText(display_frame, f"[FOTO DIKUNCI & TERSIMPAN] - TEKAN [SPACE] UNTUK KEMBALI LIVE", (w - 630, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (100, 255, 255), 1)
                cv2.putText(display_frame, f"ALARM AUDIO: DIJEDA SEMENTARA | Rentang Target: {alarm_duration_sec:.1f}s", (22, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 180, 180), 1)
            else:
                # Tampilan Saat Live Scanning
                live_is_rapi = curr_smooth_prob >= optimal_th
                live_conf = (curr_smooth_prob if live_is_rapi else (1.0 - curr_smooth_prob)) * 100
                live_color = (0, 220, 0) if live_is_rapi else (0, 0, 240)
                live_label = "PENATAAN RAPI" if live_is_rapi else "PENATAAN BERANTAKAN"
                
                header_text = f"LIVE: {live_label} ({live_conf:.1f}%)"
                sub_text = f"Peluang Rapi: {curr_smooth_prob:.1%} | Peluang Berantakan: {(1-curr_smooth_prob):.1%} | Ambang: {optimal_th:.2f} | Latensi: {curr_latency:.2f}s"
                
                # Baris 1: Status Utama & Titik Deteksi
                cv2.circle(display_frame, (35, 38), 10, live_color, -1)
                cv2.putText(display_frame, header_text, (55, 45), cv2.FONT_HERSHEY_DUPLEX, 0.95, live_color, 2)
                
                # Baris 2: Detail Probabilitas
                cv2.putText(display_frame, sub_text, (25, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (230, 230, 230), 1)
                
                # Baris 3: Widget Status Alarm Audio & Countdown Timer
                if audio_notifier.is_muted:
                    alarm_hud_text = f"[ALARM MUTE] Suara dinonaktifkan. Tekan [M] untuk mengaktifkan | Target: {alarm_duration_sec:.1f}s"
                    cv2.putText(display_frame, alarm_hud_text, (25, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (160, 160, 160), 1)
                elif live_is_rapi:
                    alarm_hud_text = f"[ALARM SIAGA] Pemicu: {alarm_duration_sec:.1f}s tidak rapi | Status: RAPI (Aman)"
                    cv2.putText(display_frame, alarm_hud_text, (25, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 220, 180), 1)
                else:
                    # Keadaan TIDAK RAPI: Hitung sisa waktu dan visualisasikan progress bar
                    elapsed = (now - tidak_rapi_start_time) if tidak_rapi_start_time else 0.0
                    if elapsed < alarm_duration_sec:
                        sisa = max(0.0, alarm_duration_sec - elapsed)
                        alarm_hud_text = f"[PERINGATAN] Tidak Rapi: {elapsed:.1f}s / {alarm_duration_sec:.1f}s -> Audio aktif dalam {sisa:.1f}s!"
                        cv2.putText(display_frame, alarm_hud_text, (25, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 190, 255), 1)
                        
                        # Mini Progress Bar Countdown
                        pbar_w, pbar_h = 240, 10
                        pbar_x, pbar_y = w - pbar_w - 25, 98
                        cv2.rectangle(display_frame, (pbar_x, pbar_y), (pbar_x + pbar_w, pbar_y + pbar_h), (40, 40, 45), -1)
                        ratio = min(1.0, elapsed / alarm_duration_sec)
                        fill_w = int(pbar_w * ratio)
                        # Transisi warna: Kuning -> Oranye/Merah
                        bar_b = int(255 * (1.0 - ratio))
                        bar_g = int(180 * (1.0 - ratio * 0.7))
                        cv2.rectangle(display_frame, (pbar_x, pbar_y), (pbar_x + fill_w, pbar_y + pbar_h), (0, bar_g, 255), -1)
                        cv2.rectangle(display_frame, (pbar_x, pbar_y), (pbar_x + pbar_w, pbar_y + pbar_h), (100, 100, 100), 1)
                    else:
                        # Ambang Waktu Tercapai: ALARM AKTIF & BERSUARA
                        blink = (int(now * 3) % 2) == 0
                        alert_color = (0, 0, 255) if blink else (0, 140, 255)
                        audio_state_txt = "MEMUTAR SUARA NOTIFIKASI..." if audio_notifier.is_playing else "MENUNGGU PEMBERSIHAN..."
                        alarm_hud_text = f"[ALARM AKTIF!] Sepatu Tidak Rapi >= {alarm_duration_sec:.1f}s | {audio_state_txt}"
                        cv2.putText(display_frame, alarm_hud_text, (25, 108), cv2.FONT_HERSHEY_DUPLEX, 0.52, alert_color, 2)
                
                # Bar Visual Live Probabilitas di Kanan Atas
                bar_w, bar_h = 240, 18
                bar_x, bar_y = w - bar_w - 25, 28
                cv2.rectangle(display_frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), 1)
                fill_w = int(bar_w * curr_smooth_prob)
                cv2.rectangle(display_frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), live_color, -1)
                # Garis Ambang Batas (Threshold)
                th_x = int(bar_x + bar_w * optimal_th)
                cv2.line(display_frame, (th_x, bar_y - 4), (th_x, bar_y + bar_h + 4), (255, 255, 255), 2)
                cv2.putText(display_frame, f"Rapi: {curr_smooth_prob*100:.0f}%", (bar_x, bar_y + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (200, 200, 200), 1)
                cv2.putText(display_frame, f"Th: {optimal_th:.2f}", (th_x - 18, bar_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1)

            # Banner Bawah (Footer Kontrol)
            cv2.rectangle(display_frame, (0, h - 35), (w, h), (14, 14, 18), -1)
            mode_str = "STATUS: TERKUNCI" if is_frozen else "STATUS: LIVE"
            footer_txt = f"{mode_str} | [C] Layar Bersih | [SPACE] Jepret | [TAB] Cam | [+/-] Alarm ({alarm_duration_sec:.0f}s) | [M] Mute | [Q] Keluar"
            cv2.putText(display_frame, footer_txt, (15, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (215, 215, 215), 1)
        else:
            # MODE CLEAR VIEW: Layar 100% bersih tanpa banner penutup yang menghalangi sepatu
            # Hanya tampilkan baris indikator minimalis transparan di paling bawah
            live_is_rapi = curr_smooth_prob >= optimal_th
            badge_color = (0, 220, 0) if live_is_rapi else (0, 0, 240)
            status_word = "RAPI" if live_is_rapi else "BERANTAKAN"
            cv2.circle(display_frame, (20, h - 16), 7, badge_color, -1)
            clear_info = f"[CLEAR VIEW] Status: {status_word} ({curr_smooth_prob*100:.0f}%) | Tekan [C] untuk tampilkan HUD penuh | [Q] Keluar"
            cv2.putText(display_frame, clear_info, (35, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)
        
        cv2.imshow(win_name, display_frame)
        
    is_running = False
    audio_notifier.stop()
    cap.release()
    cv2.destroyAllWindows()
    print("[+] Aplikasi Camo Studio ditutup.")

# ==============================================================================
# 6. ENTRY POINT DENGAN PARSER PARAMETER COMMAND-LINE
# ==============================================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="ShoeSense AI - Klasifikasi Penataan Sepatu Camo Studio dengan Alarm Audio")
    parser.add_argument('kamera', nargs='?', default=None, type=int, help="Index kamera (opsional)")
    parser.add_argument('durasi', nargs='?', default=None, type=float, help="Durasi deteksi tidak rapi dalam detik (opsional, default: 5.0)")
    parser.add_argument('-c', '--cam-idx', type=int, default=None, help="Index nomor kamera (misal 0, 1, 2)")
    parser.add_argument('-d', '--durasi-alarm', type=float, default=5.0, help="Rentang waktu deteksi tidak rapi sebelum alarm berbunyi (default: 5.0 detik)")
    parser.add_argument('-a', '--audio', type=str, default=None, help="Path ke file audio notifikasi mp3 kustom")
    
    args, unknown = parser.parse_known_args()
    
    cam_index = args.cam_idx if args.cam_idx is not None else args.kamera
    durasi_alarm = args.durasi if args.durasi is not None else args.durasi_alarm
    
    run_camo_app(default_cam_idx=cam_index, initial_alarm_duration=durasi_alarm, audio_path=args.audio)
