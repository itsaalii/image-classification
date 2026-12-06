"""
================================================================================
SHOESENSE AI - REACT 19 + TYPESCRIPT + VITE + TAILWIND CSS DASHBOARD SERVER
METODE: REGULARIZED WEIGHTED SOFT VOTING ENSEMBLE (43 FITUR DOMAIN-INVARIANT)
================================================================================
Backend server modern berbasis Flask:
- Melayani REST API (/predict, /api/info, /api/health) dengan dukungan CORS penuh.
- Melayani SPA (Single Page Application) hasil kompilasi React 19 dari folder frontend/dist.
- Tanpa Streamlit (100% Native React 19 + TypeScript + Vite + Tailwind CSS).
================================================================================
"""

import os
import sys
import io
import json
import time
import base64
import socket
import select
import ipaddress
import webbrowser
import threading
import urllib.request
import urllib.error
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor
import cv2
import joblib
import numpy as np
from flask import Flask, request, jsonify, send_from_directory, send_file, Response

from feature_extractor import (
    FEATURE_CATEGORY_COUNTS,
    extract_43_features,
    load_image_exif_bgr,
)

# ==============================================================================
# 1. MEMUAT BUNDLE MODEL WEIGHTED SOFT VOTING
# ==============================================================================
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
BUNDLE_PATH = os.path.join(BASE_DIR, 'model_terbaik_penataan_sepatu.pkl')

if not os.path.exists(BUNDLE_PATH):
    print(f"[!] File model '{BUNDLE_PATH}' tidak ditemukan!")
    sys.exit(1)

print(f"[+] Memuat model klasifikasi dari '{os.path.basename(BUNDLE_PATH)}'...")
bundle = joblib.load(BUNDLE_PATH)

model = bundle['model']
scaler = bundle['scaler']
fitur_cols = bundle['fitur_cols']
meta = bundle.get('metadata', {})
optimal_th = float(bundle.get('optimal_threshold', 0.48))
acc_cv = float(bundle.get('accuracy', bundle.get('accuracy_cv', 0.8931)))
acc_simlive = float(bundle.get('accuracy_simlive', 0.8793))
roc_auc = float(bundle.get('roc_auc', 0.9395))
model_name = meta.get('nama_model', 'Regularized Weighted Soft Voting Ensemble (SVM:2, ET:2, GB:1.5, LR:1)')
kategori_fitur = meta.get('kategori_fitur', FEATURE_CATEGORY_COUNTS)

print(f"[+] Model Aktif   : {model_name} ({len(fitur_cols)} Fitur Domain-Invariant)")
print("[+] Komposisi     : 3 HSV/Kontras + 9 GLCM Multi-Arah + 4 Tepi + 11 HOG + 4 Hough + 6 Bentuk + 6 SIFT")
print(f"[+] Akurasi CV    : {acc_cv:.2%} (GroupCV Clean) | {acc_simlive:.2%} (SimLive) | ROC AUC: {roc_auc:.4f} | Th: {optimal_th:.2f}")

# ==============================================================================
# 2. EKSTRAKSI 43 FITUR DOMAIN-INVARIANT (SHARED MODULE feature_extractor.py)
# ==============================================================================
def extract_features_for_model(img_bgr):
    return extract_43_features(img_bgr, fitur_cols=fitur_cols)

# Alias kompatibilitas
extract_24_features = extract_features_for_model
extract_38_features = extract_features_for_model
extract_features = extract_features_for_model

# ==============================================================================
# 3. KONFIGURASI FLASK SERVER & STATIC ROUTING (REACT 19 SPA)
# ==============================================================================
FRONTEND_DIST = os.path.join(BASE_DIR, 'frontend', 'dist')
app = Flask(__name__, static_folder=FRONTEND_DIST, static_url_path='')

@app.after_request
def add_cors_headers(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization'
    return response

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'server_time': time.time(),
        'model_loaded': True
    })

@app.route('/api/info', methods=['GET'])
def model_info():
    return jsonify({
        'nama_model': model_name,
        'akurasi': acc_cv,
        'akurasi_simlive': acc_simlive,
        'roc_auc': roc_auc,
        'threshold': optimal_th,
        'total_fitur': len(fitur_cols),
        'fitur_cols': fitur_cols,
        'kategori_fitur': kategori_fitur,
    })

def run_inference_on_bgr(img_bgr, start_time=None):
    """Jalankan ekstraksi 43 fitur dan inferensi model ensemble pada citra BGR."""
    if start_time is None:
        start_time = time.time()

    x_vec, fitur_dict = extract_features_for_model(img_bgr)
    x_scaled = scaler.transform(x_vec)

    prob_rapi = float(model.predict_proba(x_scaled)[0, 1])
    prob_berantakan = 1.0 - prob_rapi
    is_rapi = bool(prob_rapi >= optimal_th)
    confidence = float((prob_rapi if is_rapi else prob_berantakan) * 100.0)

    # Buat Thumbnail Base64 untuk pratinjau ringan & riwayat localStorage
    h, w = img_bgr.shape[:2]
    scale = min(240 / w, 240 / h)
    img_thumb = cv2.resize(img_bgr, (max(1, int(w * scale)), max(1, int(h * scale))))
    _, buffer = cv2.imencode('.jpg', img_thumb)
    img_b64 = base64.b64encode(buffer).decode('utf-8')

    elapsed_ms = round((time.time() - start_time) * 1000)

    return {
        'is_rapi': is_rapi,
        'prediksi': 'rapi' if is_rapi else 'berantakan',
        'confidence': confidence,
        'prob_rapi': prob_rapi,
        'prob_berantakan': prob_berantakan,
        'threshold': optimal_th,
        'features': fitur_dict,
        'image_b64': img_b64,
        'inference_time_ms': elapsed_ms
    }

@app.route('/predict', methods=['POST', 'OPTIONS'])
def predict():
    if request.method == 'OPTIONS':
        return '', 200

    start_time = time.time()
    img_bgr = None

    # Skenario 1: File multipart
    if 'file' in request.files:
        file = request.files['file']
        if file.filename != '':
            raw_bytes = file.read()
            img_bgr = load_image_exif_bgr(raw_bytes)

    # Skenario 2: Base64 JSON
    elif request.is_json and 'image' in request.json:
        b64_str = request.json['image']
        if ',' in b64_str:
            b64_str = b64_str.split(',', 1)[1]
        data = base64.b64decode(b64_str)
        img_bgr = load_image_exif_bgr(data)

    if img_bgr is None:
        return jsonify({'error': 'Citra tidak ditemukan atau format tidak didukung (harus JPG/PNG/WEBP)'}), 400

    try:
        return jsonify(run_inference_on_bgr(img_bgr, start_time))
    except Exception as e:
        return jsonify({'error': f'Gagal mengekstrak fitur atau inferensi: {str(e)}'}), 500

# ==============================================================================
# 3B. INTEGRASI ESP32-CAM UNIVERSAL (PROXY HTTP + UDP AUTO-DISCOVERY)
# ==============================================================================
DEFAULT_ESP32_URL = 'http://192.168.4.1'
ESP32_UDP_PORT = 4210
ESP32_DISCOVER_MESSAGE = b'SHOESENSE_DISCOVER'
ESP32_FALLBACK_CANDIDATES = [
    ('http://192.168.4.1', 'ap'),
    ('http://shoesense-cam.local', 'mdns'),
]

def normalize_esp32_url(raw_url: str) -> str:
    """Normalisasi URL ESP32 (menangani format 'http: 192.168.4.1', tanpa skema, atau trailing slash)."""
    cleaned = (raw_url or '').strip()
    if not cleaned:
        return DEFAULT_ESP32_URL

    # Tangani variasi ketikan seperti "http: 192.168.4.1" atau "http:192.168.4.1"
    lower = cleaned.lower()
    if lower.startswith('http:') and not lower.startswith('http://'):
        cleaned = 'http://' + cleaned[5:].lstrip(' /')
    elif lower.startswith('https:') and not lower.startswith('https://'):
        cleaned = 'https://' + cleaned[6:].lstrip(' /')
    elif '://' not in cleaned:
        cleaned = 'http://' + cleaned.lstrip('/')

    parsed = urlparse(cleaned)
    if parsed.scheme not in ('http', 'https') or not parsed.netloc:
        raise ValueError(f"Alamat URL ESP32 tidak valid: '{raw_url}'")

    return f"{parsed.scheme}://{parsed.netloc.rstrip('/')}"

_esp32_locks_guard = threading.Lock()
_esp32_host_locks: dict[str, threading.Lock] = {}

def _get_esp32_lock(full_url: str) -> threading.Lock:
    netloc = urlparse(full_url).netloc or full_url
    with _esp32_locks_guard:
        lock = _esp32_host_locks.get(netloc)
        if lock is None:
            lock = threading.Lock()
            _esp32_host_locks[netloc] = lock
        return lock

def _fetch_esp32(full_url: str, timeout: float = 5.0):
    """Kirim HTTP GET ke ESP32 dari sisi backend Python (bebas CORS browser)."""
    req = urllib.request.Request(
        full_url,
        method='GET',
        headers={
            'Accept': '*/*',
            'Cache-Control': 'no-cache',
            'User-Agent': 'ShoeSense-Backend/1.0',
        },
    )
    host_lock = _get_esp32_lock(full_url)
    with host_lock:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read(), resp.status, dict(resp.headers.items())
        except urllib.error.HTTPError as err:
            body = err.read()
            return body, err.code, dict(err.headers.items()) if err.headers else {}

def _build_esp32_device_entry(status_data: dict, base_url: str, source: str) -> dict:
    return {
        'url': base_url,
        'source': source,
        'service': status_data.get('service', 'shoesense-esp32'),
        'device_id': status_data.get('device_id', ''),
        'board': status_data.get('board', 'ESP32-CAM'),
        'camera_ready': bool(status_data.get('camera_ready', False)),
        'ip': status_data.get('ip', ''),
        'sta_ip': status_data.get('sta_ip', ''),
        'ap_ip': status_data.get('ap_ip', ''),
        'ap_ssid': status_data.get('ap_ssid', ''),
        'wifi_connected': bool(status_data.get('wifi_connected', False)),
        'ssid': status_data.get('ssid', ''),
        'rssi': int(status_data.get('rssi', 0) or 0),
        'hostname': status_data.get('hostname', 'shoesense-cam.local'),
        'port': int(status_data.get('port', 80) or 80),
        'alert_led': bool(status_data.get('alert_led', False)),
        'capture_count': int(status_data.get('capture_count', 0) or 0),
    }

def _get_udp_broadcast_targets() -> list[str]:
    targets = {'255.255.255.255'}
    local_ips = set()

    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip_str = info[4][0]
            if ip_str and not ip_str.startswith('127.'):
                local_ips.add(ip_str)
    except OSError:
        pass

    for remote in ('8.8.8.8', '192.168.4.1'):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                probe.connect((remote, 80))
                ip_str = probe.getsockname()[0]
                if ip_str and not ip_str.startswith('127.'):
                    local_ips.add(ip_str)
        except OSError:
            pass

    for ip_str in local_ips:
        try:
            net = ipaddress.IPv4Network(f"{ip_str}/24", strict=False)
            targets.add(str(net.broadcast_address))
        except ValueError:
            pass

    return list(targets)

def _udp_discover_esp32(timeout_sec: float = 1.5) -> list[dict]:
    """Broadcast 'SHOESENSE_DISCOVER' ke port UDP 4210 dan kumpulkan balasan JSON ESP32."""
    devices = []
    targets = _get_udp_broadcast_targets()

    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    except OSError:
        return devices

    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.setblocking(False)
        sock.bind(('', 0))

        for target in targets:
            try:
                sock.sendto(ESP32_DISCOVER_MESSAGE, (target, ESP32_UDP_PORT))
            except OSError:
                pass

        deadline = time.monotonic() + timeout_sec
        seen_addrs = set()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            readable, _, _ = select.select([sock], [], [], min(0.25, remaining))
            if not readable:
                continue
            try:
                data, addr = sock.recvfrom(4096)
            except OSError:
                break

            sender_ip = addr[0]
            if sender_ip in seen_addrs:
                continue
            try:
                payload = json.loads(data.decode('utf-8', errors='replace'))
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue
            if payload.get('service') != 'shoesense-esp32' and 'camera_ready' not in payload:
                continue

            seen_addrs.add(sender_ip)
            port = int(payload.get('port', 80) or 80)
            url = f"http://{sender_ip}" if port == 80 else f"http://{sender_ip}:{port}"
            devices.append(_build_esp32_device_entry(payload, url, 'udp'))
    finally:
        sock.close()

    return devices

def _probe_esp32_http(base_url: str, source: str, timeout_sec: float = 1.6):
    try:
        raw, status_code, _ = _fetch_esp32(f"{base_url}/status", timeout=timeout_sec)
        if status_code != 200:
            return None
        payload = json.loads(raw.decode('utf-8', errors='replace'))
        if not isinstance(payload, dict):
            return None
        if payload.get('service') != 'shoesense-esp32' and 'camera_ready' not in payload and 'device_id' not in payload:
            return None
        return _build_esp32_device_entry(payload, base_url, source)
    except Exception:
        return None

def _send_esp32_led_signal(base_url: str, state: str, timeout_sec: float = 3.0) -> dict:
    try:
        raw, status_code, _ = _fetch_esp32(f"{base_url}/led?state={state}", timeout=timeout_sec)
        if status_code != 200:
            return {'sent': False, 'state': state, 'error': f'HTTP {status_code} dari ESP32'}
        payload = json.loads(raw.decode('utf-8', errors='replace'))
        return {
            'sent': True,
            'state': state,
            'alert_led': bool(payload.get('alert_led', state == 'on')),
        }
    except Exception as err:
        return {'sent': False, 'state': state, 'error': str(err)}

@app.route('/api/esp32/discover', methods=['GET', 'POST'])
def esp32_discover():
    """Cari otomatis ESP32 via UDP broadcast port 4210 + cek 192.168.4.1 & shoesense-cam.local."""
    with ThreadPoolExecutor(max_workers=4) as executor:
        udp_future = executor.submit(_udp_discover_esp32, 1.5)
        probe_futures = [
            executor.submit(_probe_esp32_http, url, src, 1.6)
            for url, src in ESP32_FALLBACK_CANDIDATES
        ]

        raw_devices = []
        raw_devices.extend(udp_future.result())
        for fut in probe_futures:
            res = fut.result()
            if res is not None:
                raw_devices.append(res)

    # Deduplikasi berdasarkan URL dan hindari duplikat mDNS untuk perangkat yang sudah ketemu via IP/UDP
    source_rank = {'udp': 0, 'ap': 1, 'mdns': 2}
    raw_devices.sort(key=lambda d: (source_rank.get(d['source'], 9), d['url']))

    deduped = []
    seen_urls = set()
    seen_device_ips = set()
    for dev in raw_devices:
        url = dev['url']
        if url in seen_urls:
            continue
        dev_key = (dev.get('device_id'), dev.get('ip'))
        if dev['source'] == 'mdns' and dev.get('device_id') and dev_key in seen_device_ips:
            continue
        seen_urls.add(url)
        if dev.get('device_id') and dev.get('ip'):
            seen_device_ips.add(dev_key)
        deduped.append(dev)

    if not deduped:
        return jsonify({
            'found': False,
            'primary_url': None,
            'devices': [],
            'checked': ['udp:4210', 'http://192.168.4.1', 'http://shoesense-cam.local'],
            'message': 'ESP32-CAM belum ditemukan. Pastikan laptop terhubung ke Wi-Fi "ShoeSense-CAM" atau Wi-Fi kelas yang sama.'
        })

    primary = deduped[0]
    return jsonify({
        'found': True,
        'primary_url': primary['url'],
        'devices': deduped,
        'checked': ['udp:4210', 'http://192.168.4.1', 'http://shoesense-cam.local'],
        'message': f"Ditemukan {len(deduped)} perangkat ESP32-CAM ({primary['url']})."
    })

@app.route('/api/esp32/status', methods=['GET', 'POST'])
def esp32_status():
    raw_url = request.args.get('url')
    if not raw_url and request.is_json:
        raw_url = (request.json or {}).get('url')

    try:
        base_url = normalize_esp32_url(raw_url or DEFAULT_ESP32_URL)
    except ValueError as err:
        return jsonify({'connected': False, 'error': str(err)}), 400

    try:
        raw, status_code, _ = _fetch_esp32(f"{base_url}/status", timeout=3.5)
        if status_code != 200:
            return jsonify({'connected': False, 'url': base_url, 'error': f'ESP32 membalas HTTP {status_code}'}), 502
        payload = json.loads(raw.decode('utf-8', errors='replace'))
        entry = _build_esp32_device_entry(payload, base_url, 'direct')
        entry['connected'] = True
        return jsonify(entry)
    except urllib.error.URLError as err:
        return jsonify({
            'connected': False,
            'url': base_url,
            'error': f'Tidak dapat terhubung ke {base_url} ({err.reason})'
        }), 502
    except Exception as err:
        return jsonify({
            'connected': False,
            'url': base_url,
            'error': f'Gagal membaca status ESP32: {str(err)}'
        }), 502

@app.route('/api/esp32/capture', methods=['GET'])
def esp32_capture_proxy():
    """Proxy JPEG snapshot dari {ESP32_URL}/capture agar bebas error CORS di browser."""
    raw_url = request.args.get('url') or DEFAULT_ESP32_URL
    try:
        base_url = normalize_esp32_url(raw_url)
    except ValueError as err:
        return jsonify({'error': str(err)}), 400

    try:
        raw_timeout = request.args.get('timeout')
        req_timeout = float(raw_timeout) if raw_timeout is not None else 6.0
        req_timeout = max(1.0, min(10.0, req_timeout))
    except ValueError:
        req_timeout = 6.0

    try:
        raw, status_code, headers = _fetch_esp32(f"{base_url}/capture", timeout=req_timeout)
        if status_code != 200:
            return jsonify({'error': f'ESP32 gagal mengambil foto (HTTP {status_code})'}), 502
        if not raw or len(raw) < 100:
            return jsonify({'error': 'Data gambar dari ESP32 kosong atau rusak'}), 502

        resp = Response(raw, status=200, mimetype='image/jpeg')
        resp.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate'
        device_id = headers.get('X-Device-Id')
        if device_id:
            resp.headers['X-Device-Id'] = device_id
        return resp
    except urllib.error.URLError as err:
        return jsonify({'error': f'Gagal terhubung ke {base_url}: {err.reason}'}), 502
    except Exception as err:
        return jsonify({'error': f'Gagal mengambil foto dari ESP32: {str(err)}'}), 502

@app.route('/api/esp32/led', methods=['GET', 'POST'])
def esp32_led_control():
    data = request.get_json(silent=True) or {}
    raw_url = request.args.get('url') or data.get('url') or DEFAULT_ESP32_URL
    state = (request.args.get('state') or data.get('state') or '').strip().lower()

    if state not in ('on', 'off', 'messy', 'clean', '1', '0', 'true', 'false'):
        return jsonify({'error': "Parameter state harus 'on' atau 'off'"}), 400

    try:
        base_url = normalize_esp32_url(raw_url)
    except ValueError as err:
        return jsonify({'error': str(err)}), 400

    result = _send_esp32_led_signal(base_url, state, timeout_sec=3.0)
    if not result.get('sent'):
        return jsonify({'success': False, 'url': base_url, **result}), 502

    return jsonify({'success': True, 'url': base_url, **result})

@app.route('/api/esp32/capture-predict', methods=['POST'])
def esp32_capture_and_predict():
    """Ambil JPEG dari {ESP32_URL}/capture, jalankan model klasifikasi, lalu kirim sinyal LED on/off."""
    start_time = time.time()
    data = request.get_json(silent=True) or {}
    raw_url = data.get('url') or request.args.get('url') or DEFAULT_ESP32_URL
    auto_led = bool(data.get('auto_led', True))

    try:
        base_url = normalize_esp32_url(raw_url)
    except ValueError as err:
        return jsonify({'error': str(err)}), 400

    # 1. Tarik gambar JPEG terbaru dari {ESP32_URL}/capture melalui backend Python
    try:
        raw_bytes, status_code, headers = _fetch_esp32(f"{base_url}/capture", timeout=8.0)
    except urllib.error.URLError as err:
        return jsonify({'error': f'Gagal menghubungi ESP32 di {base_url}: {err.reason}'}), 502
    except Exception as err:
        return jsonify({'error': f'Gagal menarik gambar dari ESP32: {str(err)}'}), 502

    if status_code != 200:
        err_msg = f'ESP32 membalas HTTP {status_code} saat /capture'
        try:
            err_json = json.loads(raw_bytes.decode('utf-8', errors='replace'))
            if isinstance(err_json, dict) and err_json.get('error'):
                err_msg = f"ESP32: {err_json['error']}"
        except Exception:
            pass
        return jsonify({'error': err_msg}), 502

    img_bgr = load_image_exif_bgr(raw_bytes)
    if img_bgr is None:
        return jsonify({'error': 'Frame dari ESP32 bukan gambar JPEG yang valid'}), 502

    # 2. Jalankan model klasifikasi penataan sepatu
    try:
        result = run_inference_on_bgr(img_bgr, start_time)
    except Exception as err:
        return jsonify({'error': f'Gagal mengekstrak fitur atau inferensi: {str(err)}'}), 500

    # Sertakan gambar asli ESP32 (640x480 JPEG) agar UI menampilkan foto jernih
    result['captured_image_b64'] = base64.b64encode(raw_bytes).decode('utf-8')
    result['esp32_url'] = base_url
    result['device_id'] = headers.get('X-Device-Id', '')

    # 3. Kirim sinyal ke {ESP32_URL}/led?state=on jika berantakan, atau state=off jika normal/rapi
    if auto_led:
        led_state = 'off' if result['is_rapi'] else 'on'
        led_sync = _send_esp32_led_signal(base_url, led_state, timeout_sec=3.0)
        led_sync['enabled'] = True
        result['led_sync'] = led_sync
    else:
        result['led_sync'] = {'enabled': False, 'sent': False}

    return jsonify(result)

# Endpoint Audio Notifikasi
@app.route('/audio/notif-tidak-rapi.mp3')
def serve_audio_alert():
    audio_path = os.path.join(BASE_DIR, 'ElevenLabs_2026-11-30T16_04_28_Mona - Storyteller_pvc_s50_sim75_v4.mp3')
    if os.path.exists(audio_path):
        return send_file(audio_path, mimetype='audio/mpeg')
    return jsonify({'error': 'File audio notifikasi tidak ditemukan'}), 404

# Endpoint untuk membuka aplikasi Camo Studio Desktop
@app.route('/api/launch-camo', methods=['POST'])
def launch_camo():
    if sys.platform != 'win32' and not os.environ.get('DISPLAY'):
        return jsonify({
            'success': False,
            'error': 'Camo Studio desktop hanya tersedia di desktop lokal dengan GUI/kamera.'
        }), 400
    try:
        import subprocess
        camo_script = os.path.join(BASE_DIR, 'camo_kamera_hp.py')
        if not os.path.exists(camo_script):
            return jsonify({'success': False, 'error': 'Skrip camo_kamera_hp.py tidak ditemukan'}), 404
        subprocess.Popen([sys.executable, camo_script])
        return jsonify({'success': True, 'message': 'Jendela Camo Studio berhasil dibuka'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

# Routing Single Page Application (React 19)
@app.route('/', defaults={'path': ''})
@app.route('/<path:path>')
def serve_spa(path):
    if path != "" and os.path.exists(os.path.join(FRONTEND_DIST, path)):
        return send_from_directory(FRONTEND_DIST, path)
    elif os.path.exists(os.path.join(FRONTEND_DIST, 'index.html')):
        return send_from_directory(FRONTEND_DIST, 'index.html')
    else:
        return (
            """
            <html>
                <head><title>ShoeSense AI - Build Pending</title></head>
                <body style="font-family:sans-serif; text-align:center; padding:50px; background:#0f172a; color:#f8fafc;">
                    <h2>Folder kompilasi React 'frontend/dist' belum ditemukan</h2>
                    <p>Silakan jalankan perintah berikut di folder proyek untuk mengompilasi frontend:</p>
                    <pre style="background:#1e293b; padding:15px; border-radius:8px; display:inline-block;">cd frontend && npm install && npm run build</pre>
                </body>
            </html>
            """,
            404
        )

# ==============================================================================
# 4. PEMILIHAN PORT & LAUNCHER
# ==============================================================================
def find_available_port(start_port=5000, max_attempts=20):
    for port in range(start_port, start_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(('127.0.0.1', port)) != 0:
                return port
    return start_port

def run_app():
    host = os.environ.get('HOST', '127.0.0.1')
    env_port = os.environ.get('PORT')
    port = int(env_port) if env_port else find_available_port(5000)
    open_browser = os.environ.get('OPEN_BROWSER', '1') == '1'
    url = f"http://{host}:{port}"
    print("\n" + "=" * 75)
    print(" 👟 SHOESENSE AI - REACT 19 + TYPESCRIPT + VITE + TAILWIND CSS")
    print(f" [+] Server berjalan di : {url}")
    print(f" [+] Frontend Build     : {FRONTEND_DIST}")
    if open_browser:
        print(" [+] Membuka antarmuka otomatis di browser default Anda...")
    print("=" * 75 + "\n")

    if open_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host=host, port=port, debug=False)

if __name__ == '__main__':
    run_app()
