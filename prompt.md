dari project ini, saya ingin menyambungkan project laptop saya ke ESP32-CAM yang SUDAH di-flash firmware universal
(source code ESP32 saya lampirkan sebagai referensi, atau spesifikasinya di bawah).
ATURAN WAJIB:
- JANGAN ubah atau buat kode Arduino/ESP32! Cukup modifikasi kode di sisi laptop/project saya saja.
Spesifikasi ESP32-CAM yang sudah berjalan:
- Default URL (Hotspot AP "ShoeSense-CAM"): http: 192.168.4.1
- GET /capture -> mengembalikan gambar JPEG terbaru (image/jpeg, 640x480)
- GET /status -> mengembalikan JSON status kamera (device_id, camera_ready, ip, rssi)
- GET /led?state=on atau /led?state=off -> menyalakan/mematikan LED indikator di ESP32
- UDP Broadcast port 4210 dengan pesan "SHOESENSE_DISCOVER" -> membalas JSON info & IP ESP32 (untuk
fitur cari otomatis jika pakai Wi-Fi kelas yang sama)
Tolong tambahkan ke project saya:
1. Input alamat URL ESP32 (default "http: 192.168.4.1") dan tombol "Cari Otomatis" (UDP port 4210
+ cek 192.168.4.1 & shoesense-cam.local).
2. Tombol "Ambil Foto & Prediksi dari ESP32" yang menarik JPEG dari {ESP32_URL}/capture lewat
backend Python (agar tidak kena error CORS di browser), menampilkan fotonya, lalu menjalankan model
klasifikasi/deteksi saya.
3. Setelah prediksi keluar, kirim sinyal ke {ESP32_URL}/led?state=on jika hasilnya berantakan, atau state=off jika normal