import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from konteks import Toko, baca_harga, banding_tepat, muat, muat_transaksi, siapkan, tulis_banding, tulis_daftar


@pytest.fixture(scope="module")
def toko():
    return Toko(muat(ROOT / "data"), muat_transaksi(ROOT / "data"))


@pytest.mark.parametrize("tanya, jenis", [
    ("ada laptop di bawah 5 juta?", "harga"),
    ("laptop termurah apa?", "murah"),
    ("laptop asus termurah", "tidak_ditemukan"),
    ("mouse terlaris", "top"),
    ("bandingkan SSD Midasforce dan RX7", "banding"),
    ("berapa stok elektronik?", "kategori"),
    ("kategori apa saja yang ada?", "daftar_kategori"),
    ("riwayat transaksi SSD Midasforce", "riwayat"),
    ("Harga Mouse Gaming Mouse Terlaris HP M160", "produk"),
    ("Berapa harga VIJIM Video LED VL81 RECHARGEABLE BATTERY 3500K-5600K Video Light?", "produk"),
    ("Produk apa yang stoknya tinggal sedikit?", "low"),
    ("Berapa harga produk tersebut?", "perlu_nama"),
    ("harga Kindle Oasis", "tidak_ditemukan"),
    ("messi vs ronaldo siapa lebih bagus", "luar_topik"),
    ("Siapa juara Piala Dunia 2022?", "luar_topik"),
])
def test_jenis(toko, tanya, jenis):
    assert toko.konteks(tanya)["jenis"] == jenis


@pytest.mark.parametrize("teks, lo, hi", [
    ("di bawah 5 juta", None, 5e6), ("maksimal 100rb", None, 1e5), ("di atas 1,5 juta", 1.5e6, None),
    ("2-4 juta", 2e6, 4e6), ("antara 100.000 dan 200.000", 1e5, 2e5), ("stok di bawah 10", None, None),
])
def test_baca_harga(teks, lo, hi):
    assert baca_harga(teks)[:2] == (lo, hi)


def test_laptop_bukan_aksesori(toko):
    d = toko.konteks("ada laptop di bawah 5 juta?")["data"]
    p = toko.p[toko.p["nama"].str.contains("Lenovo Thinkpad T410")]
    assert list(d["SKU"]) == list(p["SKU"])


def test_rujukan_memakai_produk_terakhir(toko):
    _, _, sku, _ = siapkan(toko, "Berapa harga SSD Midasforce 128GB?")
    assert sku == "SKU00003"
    assert siapkan(toko, "Stoknya berapa?", sku)[3]["data"].iloc[0]["SKU"] == sku


def test_daftar_sesuai_rentang(toko):
    k = toko.konteks("5 produk kategori gaming antara 100 ribu dan 200 ribu")
    assert len(k["data"]) == 5 and k["data"]["harga"].between(1e5, 2e5).all()
    assert tulis_daftar(k).count("Rp") == 5


def test_kesimpulan_banding_salah_terdeteksi(toko):
    k = toko.konteks("bandingkan SSD Midasforce dan RX7")
    benar = tulis_banding(k)
    assert benar.endswith("adalah SSD 128GB RX7 GARANSI RESMI 3THN.") and banding_tepat(benar, k)
    assert not banding_tepat(benar.replace("adalah SSD 128GB RX7 GARANSI RESMI 3THN", "adalah SSD Midasforce 128 Gb - Tanpa Caddy"), k)


def test_salinan_konteks_sama():
    """konteks.py di folder Tuning harus identik; jika beda, format training dan aplikasi tidak cocok."""
    lain = ROOT.parent / "ShopAssist_AI_Tuning" / "konteks.py"
    assert lain.read_text(encoding="utf-8") == (ROOT / "konteks.py").read_text(encoding="utf-8")
