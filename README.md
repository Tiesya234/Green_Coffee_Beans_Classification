# 🫘 Green Coffee Beans Classification

Aplikasi klasifikasi jenis biji kopi Arabika (*Green Coffee Beans*) menggunakan pendekatan **Hybrid Edge Detection dan Transfer Learning berbasis ResNet101**.

Proyek ini merupakan bagian dari **Tugas Akhir (Skripsi)** pada Program Studi Informatika, Universitas Bengkulu. Penelitian ini mengimplementasikan model *Deep Learning* untuk mengklasifikasikan citra biji kopi Arabika ke dalam empat kelas, yaitu Defect, Longberry, Peaberry, dan Premium.

Model menggunakan kombinasi fitur visual RGB dan informasi tepi (*edge map*) yang dihasilkan melalui algoritma Canny Edge Detection. Aplikasi dikembangkan menggunakan Streamlit sehingga pengguna dapat mengunggah gambar biji kopi dan memperoleh hasil klasifikasi beserta nilai *confidence* dan probabilitas setiap kelas.

## 🌐 Demo Aplikasi

Aplikasi dapat diakses secara langsung melalui tautan berikut:

**[☕ Green Coffee Beans Classification - Live Demo](https://greencoffeebeansclassification-kph2ds8jkyozj8sr993u8u.streamlit.app/)**

Pengguna dapat mencoba aplikasi dengan mengunggah gambar biji kopi Arabika dalam format JPG, JPEG, atau PNG untuk mendapatkan hasil klasifikasi secara otomatis.

## 🎓 Informasi Tugas Akhir

**Jenis Proyek:** Tugas Akhir (Skripsi)

**Judul Penelitian:**

*KLASIFIKASI JENIS BIJI KOPI ARABIKA MENGGUNAKAN ARSITEKTUR HYBRID DUAL-BRANCH CANNY EDGE DETECTION DAN TRANSFER LEARNING BERBASIS RESNET DENGAN VISUALISASI GRAD-CAM*

**Bidang Penelitian:** Artificial Intelligence dan Machine Learning

**Program Studi:** Informatika

**Institusi:** Universitas Bengkulu

## 🎯 Gambaran Umum Proyek

Penelitian ini bertujuan untuk mengimplementasikan pendekatan hybrid yang menggabungkan informasi warna dan tekstur visual dari citra RGB dengan informasi bentuk dan batas objek melalui Canny Edge Detection.

Model menggunakan dua cabang input:

- **Cabang RGB:** Mengekstraksi fitur visual dari citra RGB menggunakan ResNet101.
- **Cabang Edge:** Mengekstraksi informasi tepi objek dari hasil Canny Edge Detection menggunakan ResNet101.

Fitur dari kedua cabang kemudian digabungkan (*feature fusion*) untuk menghasilkan prediksi klasifikasi.

## 🏷️ Kelas Klasifikasi

Model mengklasifikasikan biji kopi Arabika ke dalam empat kategori:

| Kelas | Deskripsi |
|---|---|
| Defect | Biji kopi yang memiliki kerusakan fisik, bentuk tidak utuh, pecah, berlubang, atau tidak sempurna. |
| Longberry | Biji kopi dengan karakteristik bentuk memanjang dan ramping. |
| Peaberry | Biji kopi dengan bentuk cenderung bulat, padat, dan simetris. |
| Premium | Biji kopi dengan karakteristik bentuk dan ukuran yang relatif seragam. |

## 🧠 Arsitektur Model

Model dikembangkan menggunakan pendekatan Hybrid ResNet101 dengan kombinasi dua jenis input:

1. Citra RGB berukuran 224 × 224 piksel.
2. *Edge Map* yang dihasilkan menggunakan algoritma Canny Edge Detection.

Kedua input diproses melalui cabang ekstraksi fitur masing-masing menggunakan ResNet101. Hasil ekstraksi fitur kemudian digabungkan menggunakan *Concatenation* dan diteruskan ke lapisan klasifikasi untuk menghasilkan prediksi empat kelas.

**Diagram Arsitektur Model:**

```text
              Input Image
                   |
          +--------+--------+
          |                 |
       RGB Image         Canny Edge
          |                 |
       ResNet101          ResNet101
          |                 |
     RGB Features      Edge Features
          |                 |
          +--------+--------+
                   |
             Concatenation
                   |
              Dense Layer
                   |
                Dropout
                   |
                Softmax
                   |
             Classification
                   |
       +-----------+-----------+
       |           |           |
     Defect    Longberry   Peaberry   Premium
```

## 📂 Dataset

Dataset yang digunakan dalam penelitian ini adalah **USK-Coffee**, yaitu dataset citra biji kopi yang diperoleh dari sumber terbuka.

Dataset terdiri dari empat kelas:

- Defect
- Longberry
- Peaberry
- Premium

Dataset telah memiliki pembagian data menjadi tiga subset, yaitu *training*, *validation*, dan *testing*.

## 🛠️ Teknologi dan Library

Teknologi serta library yang digunakan dalam pengembangan proyek ini:

| Teknologi | Kegunaan |
|---|---|
| Python | Bahasa pemrograman utama |
| TensorFlow / Keras | Framework Deep Learning |
| ResNet101 | Arsitektur Transfer Learning |
| OpenCV | Pengolahan citra dan Canny Edge Detection |
| NumPy | Operasi komputasi numerik |
| Pillow (PIL) | Membaca dan memproses gambar |
| Streamlit | Pengembangan aplikasi web |
| Git & GitHub | Version control dan penyimpanan kode serta model |

## 🚀 Fitur Aplikasi

Aplikasi menyediakan beberapa fitur utama:

- **Unggah Gambar:** Mengunggah gambar biji kopi Arabika dengan format JPG, JPEG, dan PNG.
- **Pra-pemrosesan Otomatis:** Melakukan *resize* gambar serta pra-pemrosesan citra RGB dan Canny Edge Detection.
- **Prediksi Model Hybrid:** Melakukan klasifikasi menggunakan model Hybrid ResNet101.
- **Hasil Klasifikasi:** Menampilkan hasil prediksi jenis biji kopi Arabika.
- **Confidence Score:** Menampilkan nilai keyakinan model terhadap hasil prediksi.
- **Probabilitas Kelas:** Menampilkan nilai probabilitas untuk seluruh kelas.
- **Informasi Kelas:** Menyediakan deskripsi karakteristik dari masing-masing kelas.

## 💻 Instalasi dan Penggunaan

Ikuti langkah-langkah berikut untuk menjalankan aplikasi secara lokal.

### 1. Clone Repository

```bash
git clone https://github.com/Tiesya234/Green_Coffee_Beans_Classification.git

cd Green_Coffee_Beans_Classification
```

### 2. Membuat Virtual Environment (Opsional)

```bash
python -m venv venv
```

Aktifkan virtual environment:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Instalasi Dependencies

Instal seluruh library yang dibutuhkan menggunakan perintah:

```bash
pip install -r requirements.txt
```

### 4. Menjalankan Aplikasi

Jalankan aplikasi menggunakan perintah:

```bash
streamlit run app.py
```

Setelah berhasil dijalankan, aplikasi dapat diakses melalui browser pada alamat:

```text
http://localhost:8501
```

## 📦 Model Deep Learning

File model yang digunakan dalam aplikasi disimpan melalui GitHub Releases agar file berukuran besar tidak perlu disertakan langsung di repository utama.

Aplikasi akan mengunduh model `hybrid_model.keras` secara otomatis ketika pertama kali dijalankan apabila file model belum tersedia di direktori lokal.

**Unduh Model:**

[Hybrid ResNet101 - GitHub Releases](https://github.com/Tiesya234/Green_Coffee_Beans_Classification/releases/tag/v1.0)

## 📁 Struktur Repository

Berikut merupakan gambaran struktur direktori proyek:

```text
Green_Coffee_Beans_Classification/
│
├── app.py
├── requirements.txt
├── README.md
│
├── assets/
│   └── header_bg.jpg
│
├── models/
│   └── hybrid_model.keras
│
└── ...
```

**Catatan:** Direktori `models/` dibuat secara otomatis ketika aplikasi dijalankan dan model diunduh dari GitHub Releases. File model tidak harus disimpan langsung di repository utama.

## 👩‍💻 Pengembang

**Tiesya Andriani Ramadhanti**

Mahasiswa Informatika  
Universitas Bengkulu

GitHub: [@Tiesya234](https://github.com/Tiesya234)

---

*Proyek ini dikembangkan sebagai bagian dari penelitian Tugas Akhir mengenai klasifikasi jenis biji kopi Arabika menggunakan pendekatan Hybrid Edge Detection dan Transfer Learning berbasis ResNet101 dengan visualisasi Grad-CAM.*
