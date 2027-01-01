"""Angka di jawaban dicocokkan dengan hitungan terpisah dari CSV mentah."""
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analisis import Analisis, pecah, siapkan_semua
from konteks import Toko, muat, muat_transaksi, ribu, rp

T = pd.read_csv(ROOT / "data/stock_transactions.csv", encoding="utf-8-sig")
P = pd.read_csv(ROOT / "data/products_stock.csv")
U = pd.read_csv(ROOT / "data/rating_penjualan.csv")
JUAL = T[T["Jenis_Transaksi"] == "SALE"].merge(P[["Product_ID_Clean", "Kategori"]], left_on="Product_ID", right_on="Product_ID_Clean")
BLN = JUAL["Tanggal"].str[:7]


@pytest.fixture(scope="module")
def a():
    return Analisis(Toko(muat(ROOT / "data"), muat_transaksi(ROOT / "data")), ROOT / "data", hari_ini=date(2027, 1, 1))


def jawab(a, q, sku=None, daftar=()):
    return "\n".join(l or k["teks"] for l, _, k, _ in siapkan_semua(a, q, sku, daftar)[0])


def test_angka_cocok_dengan_csv(a):
    nov, okt = JUAL[BLN == "2026-11"], JUAL[BLN == "2026-10"]
    game = okt[okt["Kategori"] == "Gaming"]
    harap = {
        "penjualan bulan november": [ribu(nov["Jumlah"].sum()), ribu(len(nov)), rp(nov["Nilai_Transaksi_IDR"].sum())],
        "omzet bulan oktober kategori gaming": [rp(game["Nilai_Transaksi_IDR"].sum())],
        "berapa omzet toko?": [rp(JUAL["Nilai_Transaksi_IDR"].sum())],
        "kategori terlaris bulan november": [nov.groupby("Kategori")["Jumlah"].sum().idxmax()],
        "kategori dengan omzet tertinggi": [JUAL.groupby("Kategori")["Nilai_Transaksi_IDR"].sum().idxmax()],
        "penjualan dari 1 oktober sampai 15 oktober": [ribu(okt.loc[okt["Tanggal"] <= "2026-10-15", "Jumlah"].sum())],
        "hari apa penjualan tertinggi?": [ribu(JUAL.groupby("Tanggal")["Jumlah"].sum().max())],
        "nilai total stok toko": [rp((P["Harga_IDR"] * P["Stok_Akhir_Sintetis"]).sum())],
        "berapa barang masuk bulan november?": [ribu(T.loc[(T["Jenis_Transaksi"] == "STOCK_IN") & T["Tanggal"].str.startswith("2026-11"), "Jumlah"].sum())],
        "berapa persen ulasan positif?": [ribu((U["Sentiment"] == "Positive").sum()), ribu((U["Sentiment"] == "Negative").sum())],
        "berapa ulasan dengan emosi marah?": [ribu((U["Emotion"] == "Anger").sum())],
        "berapa produk di bawah 50 ribu?": [ribu((P["Harga_IDR"] <= 50000).sum())],
        "produk yang terjual lebih dari 400 unit": [f"Ada {(P['Total_Stock_Out_Sintetis'] > 400).sum()} produk"],
        "produk yang tidak pernah direstock": [ribu((P["Total_Stock_In_Sintetis"] == 0).sum())],
        "rata-rata penjualan per hari": [ribu(JUAL["Jumlah"].sum() / 90)],
        "total stok mouse": [ribu(P.loc[P["Nama_Produk"].str.contains(r"\bmouse\b", case=False), "Stok_Akhir_Sintetis"].sum())],
    }
    salah = {q: (v, jawab(a, q)) for q, v in harap.items() if not all(x in jawab(a, q) for x in v)}
    assert not salah


@pytest.mark.parametrize("tanya, isi", [
    ("SSD Midasforce dari kota mana?", "Jakarta Barat"),
    ("berapa harga 3 unit SSD Midasforce?", "Rp639.000"),
    ("selisih harga SSD Midasforce dan RX7", "Rp157.000"),
    ("apakah stok iPhone XR cukup untuk 500 unit?", "Tidak cukup"),
    ("produk termahal kedua", "iPad Air 4"),
    ("apakah iPhone XR lebih laris dari Xiaomi Redmi Note 10s?", "Penjualan tertinggi: Xiaomi"),
    ("penjualan bulan ini", "tidak ada data transaksi"),
    ("apakah ada diskon?", "tidak tersedia"),
    ("siapa presiden indonesia", "hanya bisa membantu"),
    ("ibu kota jepang apa", "hanya bisa membantu"),
])
def test_jawaban(a, tanya, isi):
    assert isi in jawab(a, tanya)


def test_lanjutan(a):
    assert "Rp5.112.000" in jawab(a, "omzetnya berapa?", "SKU00003")
    assert "SKU00003" in jawab(a, "yang nomor 2 berapa stoknya?", daftar=["SKU00001", "SKU00003"])


def test_dua_pertanyaan():
    assert len(pecah("harga SSD Midasforce dan kategori apa saja yang ada")) == 2
    assert len(pecah("produk termahal di toko dan berapa stoknya")) == 1


def test_soal_training_tetap_dijawab_model(a):
    """Pertanyaan yang sudah dikuasai model tidak boleh diambil alih."""
    soal = json.loads((ROOT.parent / "ShopAssist_AI_Tuning/dataset_v2_eval.json").read_text(encoding="utf-8"))
    for x in soal:
        h = siapkan_semua(a, x["conversations"][1]["value"].split("PERTANYAAN: ")[-1], "SKU00003")[0]
        assert len(h) == 1 and h[0][2]["jenis"] != "analisis", h[0][3]
