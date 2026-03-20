# GlaucomaAI - Medical AI Web Application

GlaucomaAI adalah aplikasi web medis berbasis kecerdasan buatan (Artifical Intelligence) yang dirancang secara profesional untuk membantu deteksi penyakit Glaukoma dari citra gambar retina fundus. 

Aplikasi ini mengadopsi metodologi Machine Learning yang lengkap: mulai dari pra-pemrosesan (pre-processing), ektraksi fitur semantik dan klinis, prediksi dengan _hybrid ensemble_, hingga fitur _Explainable AI_ dan _Uncertainty Estimation_ (Estimasi Ketidakpastian).

---

## 🚀 1. Fitur Utama Website

Aplikasi ini dibagi menjadi dua bagian antarmuka utama untuk pengguna:

### A. Screening Workspace (Ruang Kerja Medis)
Tempat utama bagi dokter atau pengguna untuk mengunggah dan menganalisis gambar mata.
- **Single Eye / Patient-Level Toggle:** Pengguna bisa mengunggah satu gambar mata saja (kiri atau kanan), atau mode Level-Pasien untuk mengunggah kedua mata (OD & OS) secara bersamaan untuk mendapat aggregasi skor akhir.
- **Quality Gate Filter:** Sistem akan otomatis menolak gambar yang terlalu buram (menggunakan perhitungan *Laplacian Variance*) untuk mencegah kesalahan diagnosis (*misdiagnosis*).
- **Preprocessing Panel:** Menyajikan komparasi gambar asli (*Original*) dengan gambar yang sudah diperjelas secara otomatis oleh sistem (menggunakan *Auto-crop* dan metode *CLAHE*).
- **Clinical Feature Extraction (CDR):** Sistem komputer memisahkan *Optic Disc* dan *Optic Cup* pada retina secara otomatis. Kemudian sistem menghitung dan menampilkan *Cup-to-Disc Ratio (CDR)* secara visual.
- **Model Classifier Selector:** Opsi untuk memilih jenis analisis AI yang digunakan (XGBoost, MLP Neural Net, atau Hybrid Ensemble). Hybrid Ensemble menggabungkan keduanya menggunakan perhitungan matematika (soft-voting) untuk akurasi tertinggi.
- **Uncertainty Estimation (Ketidakpastian):** Setiap prediksi AI akan diukur seberapa besar mesin tersebut "ragu-ragu" (menggunakan teknik *Monte Carlo Dropout* dengan 50 simulasi jalus saraf). Jika keraguannya melebih batas, akan muncul peringatan "AMBIGUOUS / BUTUH RUJUKAN DOKTER".
- **Explainable AI (Grad-CAM):** Jika pasien terdeteksi Glaukoma, AI tidak hanya memunculkan hasil mutlak, tetapi akan memperlihatkan gambar mata dengan efek *Heatmap Overlay* (Suhu Merah) untuk menunjukkan bagian retina mana yang menjadi fokus/alasan mesin mendiagnosis penyakit tersebut.

### B. Model Evaluation Dashboard (Evaluasi Model)
Tab bagi peneliti atau akademisi untuk melihat rangkuman performa AI secara keseluruhan.
- **Metrics Dashboard:** Menampilkan persentase ketepatan model (Accuracy, AUC-ROC, F1-Score, Sensitivity, Specificity) secara presisi dengan *Confidence Interval 95%*.
- **Interactive ROC Curve:** Grafik *Receiver Operating Characteristic* untuk membandingkan performa XGBoost, MLP, dan Ensemble secara langsung.
- **Methodology Accordion:** Penjelasan langkah demi langkah tentang bagaimana AI memproses data (mulai dari pra-pemrosesan hingga prediksi akhir).
- **Statistical Significance:** Menginformasikan secara otomatis bahwa model Hybrid Ensemble menang secara matematis dibandingkan model tunggal (berdasarkan uji statistik *DeLong Test* p < 0.05).

---

## 🛠️ 2. Teknologi & Framework yang Digunakan

Aplikasi ini menggunakan arsitektur modern (Pemisahan *Frontend* dan *Backend*):

**Frontend (Antarmuka Pengguna):**
- **React.js & Vite:** Ekosistem dasar *frontend* modern yang sangat cepat.
- **Tailwind CSS:** Framework CSS untuk mengatur warna, tata letak (*layout*), bergaya *dark mode* / *glassmorphism* estetis bertema medis premium tanpa perlu menulis CSS rumit secara manual.
- **Framer Motion:** *Library* animasi khusus React untuk memberikan transisi mulus, pop-up hasil yang memukau, dan berbagai efek perpindahan layar profesional.
- **Recharts:** Untuk merender *interactive chart* seperti grafik Kurva ROC.

**Backend (Server Pemrosesan AI):**
- **Python & FastAPI:** Framework *backend* super cepat di Python untuk menampung endpoint API (tempat masuk dan keluarnya prediksi mesin).
- **PyTorch & torchvision:** Framework *Deep Learning* tingkat tinggi untuk memuat arsitektur saraf **EfficientNet-B4** dan *MLP Neural Net*.
- **XGBoost:** Library algoritma berbasis *Decision Tree* gradien statis klasik yang terkenal kuat untuk prediksi.
- **OpenCV (cv2):** Dipakai untuk memanipulasi *pixel* murni: menghitung intensitas warna, ketajaman, *auto-crop*, segmentasi saraf retina, menggambar *contour* retina.
- **Albumentations:** *Library augmentasi* dan modifikasi ukuran, kecerahan, dan kontras (CLAHE) yang kompatibel secara saintifik dengan format riset.

---

## 💻 3. Panduan Menjalankan di Komputer Lokal Secara Gratis

Pastikan Anda sudah menjalankan file bantuan yang dibuat:
1. Klik **`setup_env.bat`** (Hanya dilakukan satu kali saat pertama mengunduh. File ini akan menginstal semua keperluan *Python* PyTorch, OpenCV dan *Node.js*).
2. Klik **`run.bat`** (Untuk membuka jendela pemrosesan, yang mana akan mentautkan *Backend* ke http://localhost:8000 dan *Frontend* ke http://localhost:5173). 

---

## 🌍 4. Panduan Deployment / Meng-online-kan Website

Karena format website sudah dibagi menjadi 2 (`frontend/` dan `backend/`), maka cara meng-online-kannya harus dilakukan terpisah di 2 tempat (*platform*). Berikut rekomendasinya:

### A. Deployment Frontend (UI Web) -> Sangat Mudah & Gratis
Kode di dalam folder `frontend` bisa di-hosting ke platform website statis cepat:
- **Rekomendasi Terbaik:** **Vercel** atau **Cloudflare Pages**.
- **Caranya:**
  1. Upload (Push) seluruh folder proyek ini ke *GitHub*.
  2. Buka situs [Vercel.com](https://vercel.com). Buat akun gratis.
  3. Pilih *Add New Project*, tautkan repositori *GitHub* Anda.
  4. Bagian *Root Directory*, pastikan Anda mengubahnya (*Edit*) dengan mengetik **`frontend`**.
  5. *Framework Preset* biasanya akan otomatis terbaca sebagai **Vite**.
  6. Klik `Deploy`. Kurang dari 1 menit, web Anda siap diakses di seluruh dunia, contohnya dengan alamat `glaucomaai.vercel.app`.

### B. Deployment Backend (Python API) -> Butuh Server Agak Besar
Kode di dalam folder `backend` sedikit lebih berat karena mengandung model *Machine Learning* bergiga-giga seperti PyTorch, OpenCV, dll. Layanan hosting harus yang mendukung Python.
- **Rekomendasi Pemula (Gratis tapi Terbatas):** **Render (render.com)** atau **Railway.app**.
- **Tantangan:** Plan gratis (Free Tier) di Render hanya dibekali RAM 512 MB. PyTorch (EfficientNet) ditambah XGBoost pada saat berjalan di Python kemungkinan besar akan **memakan RAM lebih dari 512 MB** yang mengakibatkan Error `Out Of Memory (Killed)`.
- **Solusi Alternatif Hosting (Berbayar Murah / Credit Gratis):**
  - **Google Cloud Run (Google Cloud Platform)**: Dapatkan $300 saldo gratis untuk percobaan. Sangat tangguh karena Anda bisa mengatur RAM 4GB - 8GB secara khusus.
  - **AWS EC2 (Elastic Compute Cloud)**: Instance t3.small.
  - **DigitalOcean App Platform**: Menggunakan ukuran container / droplet 2 GB RAM.

- **Syarat Mutlak Deployment Backend:**
  1. File `requirements.txt` yang sudah disediakan (wajib ada).
  2. Direktori `backend/models` yang berisi model `.pth`, `.json`, dll (bisa memakan banyak kapasitas penyimapan, minimal 200MB-500MB, jadi di GitHub wajib menggunakan **Git LFS** karena ada file >100 MB).
  3. Mengubah basis *URL API* di Frontend: Di file `frontend/src/services/api.js`, ganti `baseURL: 'http://localhost:8000/api'` menjadi URL server online baru Anda nantinya (misalnya `https://glaucomaserver-api.onrender.com/api`).

**Saran Khusus:** Jika Anda hanya akan menjadikannya tugas presentasi atau sidang skripsi lokal, cukup **Gunakan cara lokal Komputer (Nomor 3) tadi saja**, itu jauh lebih stabil, bebas biaya server bulanan, kecepatannya secepat kilat (karena menggunakan CPU/GPU milik PC sendiri), dan datanya terjamin kerahasiaannya.
