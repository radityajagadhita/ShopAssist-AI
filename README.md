# ShopAssist-AI

Panduan memasukkan model hasil *fine-tuning* ke Ollama agar bisa dipakai oleh ShopAssist AI.

## Prasyarat

- [Ollama](https://ollama.com/download) sudah terpasang dan berjalan
- File model terbaru berformat `.gguf` (`qwen2.5-saft:1.5b`)
- File `Modelfile`

## Langkah-langkah

1. **Unduh file model.** Unduh file `.gguf` dan `Modelfile` dari sumber yang disediakan, lalu simpan keduanya di folder yang sama.

2. **Buka terminal di folder tersebut.** Gunakan PowerShell atau Command Prompt, lalu masuk ke folder tempat kedua file disimpan:

   ```powershell
   cd path\ke\folder\model
   ```

3. **Daftarkan model ke Ollama.**

   ```powershell
   ollama create qwen2.5-saft:1.5b -f Modelfile
   ```

   Pastikan model sudah terdaftar:

   ```powershell
   ollama list
   ```

4. **Atur nama model di `.env`.** Buka file `.env` di folder aplikasi (misalnya `ShopAssist_AI_PreTuning/.env`), lalu isi:

   ```env
   OLLAMA_MODEL=qwen2.5-saft:1.5b
   ```

   > Nama model di `.env` harus sama persis dengan nama yang dipakai saat `ollama create`.

5. **Jalankan aplikasi.**

   Terminal/powershell terpisah
   ```powershell
  ollama run qwen2.5-saft:1.5b
   ```

   ```powershell
   cd ShopAssist_AI_PreTuning
   pip install -r requirements.txt
   streamlit run app.py
   ```

## Catatan

- Jika web masih memakai model lama, hentikan Streamlit (`Ctrl+C`), jalankan ulang, lalu refresh browser.
- Model juga bisa diganti sementara lewat kolom **Model Ollama** di sidebar aplikasi.
