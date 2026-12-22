# ShopAssist AI — Pre-Tuning Starter Project

Aplikasi chatbot lokal untuk menjawab pertanyaan katalog produk, stok, dan catatan transaksi GadgetHub Store menggunakan **base LLM sebelum fine-tuning**.

## 1. Peran aplikasi ini

Aplikasi ini merupakan baseline/pre-tuning:
- Data produk dan stok dibaca dari CSV.
- Catatan transaksi dibaca dari CSV.
- `inventory.py` mencari data yang relevan.
- `ollama_client.py` mengirim pertanyaan dan konteks data ke model lokal melalui Ollama.
- `app.py` menyediakan antarmuka Streamlit.

**Fine-tuning belum dilakukan di project ini.** Teman yang bertanggung jawab pada training dapat menggunakan percakapan yang sudah disiapkan/kurasi untuk melatih model, lalu model hasil tuning bisa dipanggil dengan mengganti nama model di sidebar.

## 2. Struktur folder

```text
ShopAssist_AI_PreTuning/
├── app.py
├── inventory.py
├── ollama_client.py
├── prompts.py
├── requirements.txt
├── README.md
├── data/
│   ├── products_stock.csv
│   └── stock_transactions.csv
└── tests/
    └── test_inventory.py
```

## 3. Persiapan

### A. Install Python
Disarankan Python 3.10 atau lebih baru.

### B. Install Ollama
Unduh dan install Ollama dari https://ollama.com/download

Buka terminal lalu jalankan:

```bash
ollama pull qwen2.5:1.5b
```

Untuk menjalankan server Ollama (jika belum berjalan):

```bash
ollama serve
```

Biarkan terminal/server tersebut tetap berjalan.

### C. Install dependency aplikasi

Buka terminal pada folder project:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Lalu:

```bash
pip install -r requirements.txt
```

## 4. Menjalankan aplikasi

Pastikan Ollama aktif, lalu dari folder project jalankan:

```bash
streamlit run app.py
```

Browser akan membuka aplikasi Streamlit. Jika tidak terbuka otomatis, akses alamat lokal yang ditampilkan terminal (umumnya `http://localhost:8501`).

## 5. Contoh pertanyaan untuk pengujian baseline

Coba pertanyaan berikut satu per satu:

1. "Berapa jumlah produk yang ada di katalog?"
2. "Tampilkan ringkasan stok saat ini."
3. "Produk apa yang stoknya tinggal sedikit?"
4. "Berapa stok akhir produk SSD Midasforce 128 Gb?"
5. "Berapa harga produk tersebut?"
6. "Tampilkan catatan transaksi untuk produk SSD Midasforce."
7. "Apa perbedaan STOCK_IN dan SALE?"

Catatan: pencarian nama produk menggunakan pencocokan kata sederhana. Gunakan nama produk atau Product_ID yang cukup spesifik agar hasil lebih tepat.

## 6. Cara kerja singkat

1. Pengguna memasukkan pertanyaan melalui Streamlit.
2. `inventory.py` mencari produk/transaksi yang relevan dari CSV.
3. Catatan yang ditemukan disisipkan sebagai konteks.
4. `ollama_client.py` mengirim prompt, konteks, dan riwayat percakapan ke Ollama.
5. Base model menghasilkan jawaban.
6. Jawaban ditampilkan di Streamlit.

Arsitektur ini memakai retrieval sederhana dari CSV, bukan fine-tuning dan bukan vector database/RAG embedding.

## 7. Pembagian pekerjaan dengan anggota fine-tuning

**Bagian yang disiapkan oleh pembuat baseline:**
- Antarmuka chatbot.
- Integrasi Ollama.
- Koneksi data katalog/stok/transaksi.
- Prompt dasar.
- Contoh skenario pengujian sebelum tuning.

**Bagian anggota fine-tuning:**
- Kurasi dataset instruksi-respons.
- Format dataset untuk training.
- Fine-tuning (misalnya LoRA/QLoRA).
- Catat konfigurasi training dan training loss.
- Simpan model/adaptor hasil tuning.
- Sediakan nama model hasil tuning atau endpoint lokal.

Setelah model hasil tuning tersedia:
1. Pastikan model hasil tuning dapat dijalankan melalui Ollama (misalnya sudah dikonversi ke format yang didukung).
2. Jika model terdaftar di Ollama dengan nama lain, ubah isian "Model Ollama" pada sidebar.
3. Jalankan skenario pertanyaan yang sama untuk membandingkan jawaban base model dan model fine-tuned.

## 8. Pengujian dan dokumentasi

Simpan bukti:
- Screenshot aplikasi saat pertama dijalankan.
- Pertanyaan dan jawaban baseline.
- Bukti data CSV berhasil dibaca.
- Error yang ditemui dan solusinya.
- Setelah model fine-tuned tersedia, screenshot pertanyaan yang sama untuk perbandingan.

Jangan menyatakan model sudah fine-tuned pada tahap ini.

## 9. Catatan kualitas dan batasan data

- Dataset produk berasal dari PRDECT-ID dan dipakai sebagai sumber katalog awal.
- File stok dan transaksi merupakan **data sintetis** yang dibuat untuk simulasi.
- `Total_Terjual_Asli` dari sumber dataset bukan jumlah penjualan pada periode simulasi.
- Tidak tersedia data pelanggan, nomor pesanan, pembayaran, kurir, atau pelacakan pengiriman.
- Jangan gunakan aplikasi ini untuk transaksi bisnis sungguhan tanpa validasi dan penggantian data.

## 10. Troubleshooting

### Ollama connection refused
- Pastikan Ollama sudah terinstall dan berjalan.
- Jalankan `ollama serve` jika server belum aktif.
- Pastikan port lokal default `11434` tidak diblokir.

### Model not found
Jalankan:

```bash
ollama list
ollama pull qwen2.5:1.5b
```

Nama model di sidebar harus sama dengan nama yang muncul di `ollama list`.

### Streamlit tidak ditemukan
Aktifkan virtual environment, lalu:

```bash
pip install -r requirements.txt
```

### CSV tidak ditemukan
Pastikan dua file tetap berada di folder `data/` dengan nama:
- `products_stock.csv`
- `stock_transactions.csv`

## 11. Menjalankan tes sederhana

```bash
pip install pytest
pytest -q
```


## Data cleaning update
- Duplikasi produk digabung berdasarkan kategori + nama produk yang dinormalisasi + harga.
- Produk dengan harga berbeda tetap dipisahkan sebagai SKU berbeda.
- ID lama disimpan pada kolom `Product_ID_Asal` / `Product_ID_Asal` transaksi untuk traceability.
- Transaksi tetap dipertahankan satu per satu, tetapi diarahkan ke SKU hasil cleaning.
- Ranking terlaris dihitung dengan agregasi total unit `SALE` per SKU bersih.
- Total stok akhir dihitung dari agregasi stok produk asal dan harus tetap konsisten dengan total stok sumber.
