# 🫘 Green Coffee Beans Classification

Aplikasi klasifikasi jenis biji kopi Arabika (*Green Coffee Beans*) menggunakan pendekatan **Hybrid Edge Detection dan Transfer Learning berbasis ResNet101**.

Proyek ini mengimplementasikan model Deep Learning untuk mengklasifikasikan citra biji kopi Arabika ke dalam empat kelas, yaitu Defect, Longberry, Peaberry, dan Premium. Model menggunakan kombinasi fitur visual RGB dan informasi tepi (*edge map*) yang dihasilkan melalui algoritma Canny Edge Detection.

Aplikasi dikembangkan menggunakan Streamlit sehingga pengguna dapat mengunggah gambar biji kopi dan memperoleh hasil klasifikasi beserta nilai confidence dan probabilitas setiap kelas.

## 🎯 Project Overview

Penelitian ini bertujuan untuk mengimplementasikan pendekatan hybrid yang menggabungkan informasi warna dan tekstur visual dari citra RGB dengan informasi bentuk dan batas objek melalui Canny Edge Detection.

Model menggunakan dua cabang input:

- **RGB Branch:** Mengekstraksi fitur visual dari citra RGB menggunakan ResNet101.
- **Edge Branch:** Mengekstraksi informasi tepi objek dari hasil Canny Edge Detection menggunakan ResNet101.

Fitur dari kedua cabang kemudian digabungkan (*feature fusion*) untuk menghasilkan prediksi klasifikasi.

## 🏷️ Classification Classes

Model mengklasifikasikan biji kopi Arabika ke dalam empat kategori:

| Class | Description |
|---|---|
| Defect | Biji kopi yang memiliki kerusakan fisik, bentuk tidak utuh, pecah, atau berlubang. |
| Longberry | Biji kopi dengan karakteristik bentuk memanjang dan ramping. |
| Peaberry | Biji kopi dengan bentuk cenderung bulat dan padat. |
| Premium | Biji kopi dengan karakteristik bentuk dan ukuran yang relatif seragam. |

## 🧠 Model Architecture

Model dikembangkan menggunakan pendekatan Hybrid ResNet101 dengan kombinasi dua jenis input:

1. Input citra RGB berukuran 224 × 224 piksel.
2. Input Edge Map yang dihasilkan menggunakan algoritma Canny Edge Detection.

Kedua input diproses melalui cabang ekstraksi fitur masing-masing menggunakan ResNet101. Hasil ekstraksi fitur kemudian digabungkan menggunakan Concatenation dan diteruskan ke lapisan klasifikasi untuk menghasilkan prediksi empat kelas.

**Model Architecture:**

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

Dataset telah memiliki pembagian data training, validation, dan testing.

## 🛠️ Technologies Used

Teknologi dan library yang digunakan dalam proyek ini:

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow / Keras | Deep Learning framework |
| ResNet101 | Transfer Learning architecture |
| OpenCV | Image processing and Canny Edge Detection |
| NumPy | Numerical computation |
| Pillow (PIL) | Image loading and processing |
| Streamlit | Web application framework |
| Git & GitHub | Version control and model hosting |

## 🚀 Features

Aplikasi menyediakan beberapa fitur utama:

- **Image Upload:** Mengunggah gambar biji kopi Arabika dengan format JPG, JPEG, dan PNG.
- **Automatic Preprocessing:** Melakukan resize gambar dan preprocessing RGB serta Canny Edge Detection.
- **Hybrid Model Prediction:** Melakukan klasifikasi menggunakan model Hybrid ResNet101.
- **Classification Result:** Menampilkan hasil prediksi kelas biji kopi.
- **Confidence Score:** Menampilkan tingkat confidence dari hasil klasifikasi.
- **Class Probability:** Menampilkan probabilitas prediksi untuk seluruh kelas.
- **Class Information:** Menyediakan deskripsi karakteristik setiap kelas.

## 💻 Installation and Usage

### 1. Clone Repository

```bash
git clone https://github.com/Tiesya234/Green_Coffee_Beans_Classification.git

cd Green_Coffee_Beans_Classification
```

### 2. Create Virtual Environment (Optional)

```bash
python -m venv venv
```

Aktifkan virtual environment:

Windows:

```bash
venv\Scripts\activate
```

Linux / macOS:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run Application

```bash
streamlit run app.py
```

Aplikasi akan berjalan secara lokal dan dapat diakses melalui browser pada alamat:

```text
http://localhost:8501
```

## 📦 Model Download

Model yang digunakan dalam aplikasi disimpan melalui GitHub Releases agar file model berukuran besar tidak perlu disertakan langsung di repository utama.

Aplikasi akan mengunduh model `hybrid_model.keras` secara otomatis ketika pertama kali dijalankan apabila file model belum tersedia di direktori lokal.

**Model:** [hybrid_model.keras - GitHub Releases](https://github.com/Tiesya234/Green_Coffee_Beans_Classification/releases/tag/v1.0)

## 📁 Project Structure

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

**Note:** Direktori `models/` dibuat secara otomatis ketika aplikasi dijalankan dan model diunduh dari GitHub Releases.

## 👩‍💻 Author

**Tiesya Andriani Ramadhanti**

Informatics Engineering Student  
Universitas Bengkulu

GitHub: [@Tiesya234](https://github.com/Tiesya234)

---

*This project is part of an undergraduate research project on Arabica coffee bean classification using Hybrid Edge Detection and ResNet101-based Transfer Learning.*
