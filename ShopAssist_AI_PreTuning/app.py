"""ShopAssist AI v2 (model hasil fine-tuning). Jalankan: streamlit run app.py"""
import os
from pathlib import Path

import requests
import streamlit as st

from analisis import Analisis, siapkan_semua
from konteks import Toko, banding_tepat, gabungan_lengkap, jumlah_tepat, muat, muat_transaksi, ribu, tulis_banding, tulis_daftar

DATA_DIR = Path(__file__).parent / "data"
OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"


def baca_env(path):
    """Baca KEY=VALUE dari .env. Variabel yang sudah ada di sistem tidak ditimpa."""
    if path.exists():
        for baris in path.read_text(encoding="utf-8").splitlines():
            if "=" in baris and not baris.lstrip().startswith("#"):
                k, v = baris.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


baca_env(Path(__file__).parent / ".env")

st.set_page_config(page_title="ShopAssist AI", page_icon="🛍️", layout="wide")
st.title("🛍️ ShopAssist AI")
st.caption("Asisten GadgetHub Store — After Fine-Tuning (v2)")


@st.cache_resource
def load_toko():
    return Toko(muat(DATA_DIR), muat_transaksi(DATA_DIR))


@st.cache_resource
def load_analisis():
    return Analisis(load_toko(), DATA_DIR)


toko, analisis = load_toko(), load_analisis()


def tanya_model(model, messages):
    r = requests.post(OLLAMA_CHAT_URL, timeout=180, json={
        "model": model, "messages": messages, "stream": False,
        "options": {"temperature": 0, "num_ctx": 4096}})
    r.raise_for_status()
    return r.json()["message"]["content"]


with st.sidebar:
    st.header("Pengaturan")
    model_name = st.text_input("Model Ollama", value=os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b"))
    tampil_konteks = st.checkbox("Tampilkan konteks yang dikirim ke model")
    st.divider()
    st.write(f"Produk: **{ribu(len(toko.p))}**")
    st.write(f"Total stok: **{ribu(toko.p['stok'].sum())}** unit")
    st.write(f"Terjual: **{ribu(toko.p['terjual'].sum())}** unit")
    st.caption("Data stok dan transaksi bersifat sintetis.")
    if st.button("Bersihkan percakapan"):
        st.session_state.messages = []
        st.session_state.sku = None
        st.session_state.daftar = []
        st.rerun()

st.session_state.setdefault("messages", [])
st.session_state.setdefault("sku", None)
st.session_state.setdefault("daftar", [])

with st.expander("Ringkasan inventori", expanded=False):
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah produk", ribu(len(toko.p)))
    c2.metric("Total unit stok", ribu(toko.p["stok"].sum()))
    c3.metric("Produk low stock", ribu((toko.p["stok"] <= 10).sum()))
    st.dataframe(
        toko.p[toko.p["stok"] <= 10].sort_values(["stok", "nama"])[["SKU", "nama", "stok", "status"]].head(10),
        use_container_width=True, hide_index=True)


def tampil_tabel(tabel):
    """Daftar lengkap langsung dari dataset, karena jawaban hanya memuat 10 baris pertama."""
    for d in tabel or []:
        with st.expander(f"Lihat semua {ribu(len(d))} baris"):
            st.dataframe(d, hide_index=True)


def periksa(jawaban, k, tanya):
    """Ganti jawaban model dengan data toko kalau ada yang kurang atau salah."""
    minta_total = "berapa" in tanya.lower() or "jumlah" in tanya.lower()
    if not minta_total and not jumlah_tepat(jawaban, k):
        return tulis_daftar(k) + "\n\n*Daftar disusun ulang oleh aplikasi karena jumlah dari model tidak sesuai.*"
    if not gabungan_lengkap(jawaban, k):  # data yang ditanyakan tidak ditulis model
        return tulis_daftar(k)
    if not banding_tepat(jawaban, k):
        return tulis_banding(k) + "\n\n*Perbandingan disusun ulang oleh aplikasi karena kesimpulan dari model tidak sesuai.*"
    return jawaban


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        tampil_tabel(m.get("tabel"))

if prompt := st.chat_input("Tanyakan produk, harga, stok, atau ulasan..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        bagian, st.session_state.sku, st.session_state.daftar = siapkan_semua(
            analisis, prompt, st.session_state.sku, st.session_state.daftar)
        hasil, tabel = [], []
        for langsung, messages, k, tanya in bagian:
            if tampil_konteks:
                st.code(messages[-1]["content"] if messages and not langsung else "Dijawab langsung dari dataset, tanpa model.", language=None)
            try:
                with st.spinner("Menyusun jawaban..."):
                    hasil.append(langsung or periksa(tanya_model(model_name, messages), k, tanya))
            except requests.RequestException as exc:
                hasil.append(f"Gagal menghubungi model di Ollama.\n\nDetail: `{exc}`")
            if k["jenis"] == "daftar" and len(k["semua"]) > len(k["data"]):
                tabel.append(k["semua"][["SKU", "nama", "kategori", "harga", "stok", "terjual", "rating"]])
            elif k.get("tabel") is not None:
                tabel.append(k["tabel"])
        jawaban = "\n\n".join(hasil)
        st.markdown(jawaban)
        tampil_tabel(tabel)
    st.session_state.messages.append({"role": "assistant", "content": jawaban, "tabel": tabel})