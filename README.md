# ShopAssist-AI

Panduan memasukkan model hasil *fine-tuning* ke Ollama agar bisa dipakai oleh ShopAssist AI.

## Prasyarat

- [Ollama](https://ollama.com/download) sudah terpasang dan berjalan
- File model terbaru berformat `.gguf` (`shopassist-v2:1.5b`)
- File `Modelfile`

## Langkah-langkah

1. **Unduh file model.** Unduh file `.gguf` dan `Modelfile` dari sumber yang disediakan, lalu simpan keduanya di folder yang sama.

2. **Buka terminal di folder tersebut.** Gunakan PowerShell atau Command Prompt, lalu masuk ke folder tempat kedua file disimpan:

   ```powershell
   cd path\ke\folder\model
   ```

3. **Daftarkan model ke Ollama.**

   ```powershell
   ollama create shopassist-v2:1.5b -f Modelfile
   ```

   Pastikan model sudah terdaftar:

   ```powershell
   ollama list
   ```

4. **Atur nama model di `.env`.** Buka file `.env` di folder aplikasi (misalnya `ShopAssist_AI_PreTuning/.env`), lalu isi:

   ```env
   OLLAMA_MODEL=shopassist-v2:1.5b
   ```

   > Nama model di `.env` harus sama persis dengan nama yang dipakai saat `ollama create`.

5. **Jalankan aplikasi.**

   Terminal/powershell terpisah
   ```powershell
  ollama run shopassist-v2:1.5b
   ```

   ```powershell
   cd ShopAssist_AI_PreTuning
   pip install -r requirements.txt
   streamlit run app.py
   ```

## Melatih ulang model v2 (Google Colab, GPU T4)

1. Buka `ShopAssist_AI_Tuning/tuning_v2.ipynb` di Colab, pilih runtime **T4 GPU**.
2. Unggah ke panel Files: `dataset_v2_train.json`, `dataset_v2_val.json`, `dataset_v2_eval.json`, dan `penilaian.py`.
3. Jalankan semua sel. Checkpoint dengan loss validasi terendah dipakai otomatis, dan skor akhirnya dicetak di sel evaluasi.
4. Unduh file `.gguf`, `riwayat_training.json`, dan `hasil_tuned_v2.json`, lalu daftarkan modelnya ke Ollama seperti langkah di atas.

Membandingkan model di Ollama dengan soal yang sama:

```powershell
cd ShopAssist_AI_Tuning
python penilaian.py --model qwen2.5:1.5b
```

Jika `ShopAssist_AI_PreTuning/konteks.py` diubah, salin ke `ShopAssist_AI_Tuning/`, jalankan `python buat_dataset.py`, lalu latih ulang. Model harus dilatih dengan format konteks yang sama dengan aplikasi.

## Catatan

- Jika web masih memakai model lama, hentikan Streamlit (`Ctrl+C`), jalankan ulang, lalu refresh browser.
- Model juga bisa diganti sementara lewat kolom **Model Ollama** di sidebar aplikasi.
