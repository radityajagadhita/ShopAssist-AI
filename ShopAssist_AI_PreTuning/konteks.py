"""Satu-satunya pembuat konteks ShopAssist AI.

Dipakai oleh buat_dataset_v2.py (training) DAN app_v2.py (inference), supaya
format prompt yang dilatih sama persis dengan yang dipakai saat menjawab.
"""
import math
import re
from pathlib import Path

import pandas as pd

SYSTEM_PROMPT = (
    "Kamu adalah ShopAssist AI, asisten GadgetHub Store. Jawab dalam Bahasa Indonesia "
    "yang ramah dan ringkas.\n"
    "1. Ambil semua angka, nama produk, dan harga HANYA dari KONTEKS. Jangan menebak.\n"
    "2. Jawab hanya hal yang ditanyakan.\n"
    "3. Jika data tidak ada di KONTEKS, katakan datanya tidak ditemukan.\n"
    "4. Jika KONTEKS berisi daftar bernomor, tulis SEMUA produknya, jangan ditambah atau dikurangi, "
    "kecuali yang ditanya hanya jumlahnya.\n"
    "5. Jika pertanyaan bukan tentang toko (produk, harga, stok, penjualan, ulasan), "
    "tolak dengan sopan dan jangan menjawab isinya."
)

TOLAK = ("Maaf, saya hanya bisa membantu seputar GadgetHub Store: produk, harga, stok, "
         "penjualan, dan ulasan. Ada produk yang ingin Anda cek?")

STOP = set("""ada adakah adalah akhir apa apakah apa aja saja atau awal bagaimana gimana banyak barang
beli berapa berapakah berikan bisa bro buat bulan cari cek coba dalam dan dari data dengan di dong
gadgethub harga harganya ini itu jual jualan jumlah jumlahnya jelaskan juga ka kah kak kalau katalog
kategori ke keluar keseluruhan kira kok kondisi laku laris low lihat masih masuk mau menipis menurut
min mohon murah mahal nih nya oleh orang paling pelanggan pembeli penjualan penjualannya per positif
negatif produk produknya punya rata rating ratingnya review reviewnya ribu rp sama satu saya sebutkan
sedikit sekarang seluruh semua sentimen sentimennya emosi sih stock stok stoknya store status statusnya
sudah tampilkan tentang terbaik terbanyak tercatat terdaftar terendah terhadap terjual terlaris termahal
termurah tersebut tersedia tertinggi terkait tinggal tinggi tadi the toko tolong total transaksi tuh
ulasan ulasannya unit untuk yang yg brp kak min gan aja dimiliki memiliki mana sisa sisanya habis hampir
berstatus aman monitoring perlu dijual ditoko inventori ringkasan info informasi kasih tau tahu dapat
sebanyak minimum maksimum pilihan kata bagus tidak baik nilai skor daftar list lima tiga sepuluh
skala dilihat rekomendasi rekomendasikan rekomendasiin rekomendasinya rekomen sarankan saranin
dua empat enam tujuh delapan sembilan item macam buah halo hallo hai hi permisi tanya bertanya bantu pagi siang sore malam selamat minta kasihkan butuh pengen ingin""".split())

MAKS_DAFTAR = 10  # batas jumlah produk per jawaban
ANGKA = {"satu": 1, "dua": 2, "tiga": 3, "empat": 4, "lima": 5, "enam": 6, "tujuh": 7, "delapan": 8,
         "sembilan": 9, "sepuluh": 10}
_JML = r"(\d{1,3}|" + "|".join(ANGKA) + ")"
JUMLAH = re.compile(rf"\b{_JML}\s+(?:produk|barang|item|macam|buah|pilihan|rekomendasi)\b"
                    rf"|\brekomendasi\w*\s+(?:saya\s+|aku\s+|dong\s+)?{_JML}\b(?!\s*(?:gb|tb|ml|gr|kg|inch|cm)\b)")
REKOM = re.compile(r"\b(rekomendasi\w*|rekomen|sarankan|saranin)\b")

KATA_TOKO = re.compile(r"\b(stok|stock|harga\w*|produk\w*|barang|katalog|terjual|penjualan|laris|terlaris|"
                       r"rating\w*|ulasan\w*|review\w*|sentimen\w*|jual|sku|toko)\b")
RUJUK = re.compile(r"\b(tersebut|itu|tadi|ini)\b|\b(harga|stok|rating|ulasan|review|penjualan|sentimen|sisa|status)nya\b")
LAYANAN = re.compile(r"\b(pesanan|resi|kurir|pengiriman|dikirim|pembayaran|refund|retur|ongkir|lacak)\b")
SAPAAN = re.compile(r"^(halo+|hai+|hi|hello|pagi|siang|sore|malam|selamat \w+|assalamu\w*|terima ?kasih|makasih|thanks?)"
                    r"(\s+(kak|min|admin|bang|ya|banyak|semua))*$")
ALIAS = {"buku": "Books", "elektronik": "Electronics", "otomotif": "Automotive", "kecantikan": "Beauty",
         "kesehatan": "Health", "olahraga": "Sport", "dapur": "Kitchen", "mainan": "Toys and Hobbies",
         "makanan": "Food and Drink", "kamera": "Camera", "komputer": "Computers and Laptops",
         "laptop": "Computers and Laptops", "hp": "Phones and Tablets", "rumah tangga": "Household"}


def ribu(x):
    return f"{int(round(x)):,}".replace(",", ".")


def rp(x):
    return "Rp" + ribu(x)


def des(x):
    return f"{x:.2f}".replace(".", ",")


def kata(teks):
    return re.findall(r"[a-z0-9]+", teks.lower())


def muat(folder):
    """Baca tiga CSV di ShopAssist_AI_PreTuning/data (katalog bersih, 1.319 SKU).

    Penjualan = Total_Stock_Out_Sintetis (jumlah transaksi SALE), bukan Total_Terjual_Asli.
    Ulasan dicocokkan lewat Product_ID_Asal: PRD00001 = baris pertama file ulasan, dst.
    """
    folder = Path(folder)
    s = pd.read_csv(folder / "products_stock.csv")
    u = pd.read_csv(folder / "rating_penjualan.csv")
    if "Product_ID_Asal" not in s.columns:
        raise ValueError("products_stock.csv ini versi mentah. Pakai yang ada di ShopAssist_AI_PreTuning/data.")
    u["Product_ID"] = [f"PRD{i:05d}" for i in range(1, len(u) + 1)]
    peta = s[["Product_ID_Clean", "Nama_Produk", "Product_ID_Asal"]].copy()
    peta["Product_ID"] = peta["Product_ID_Asal"].str.split(";")
    peta = peta.explode("Product_ID").merge(u, on="Product_ID", how="left")
    if not (peta["Nama_Produk"] == peta["Product Name"]).all():
        raise ValueError("Product_ID_Asal tidak cocok dengan urutan file ulasan.")
    ulasan = peta.groupby("Product_ID_Clean").agg(
        rating=("Overall Rating", "mean"),
        pos=("Sentiment", lambda x: int((x == "Positive").sum())),
        neg=("Sentiment", lambda x: int((x == "Negative").sum())),
        emosi=("Emotion", lambda x: x.mode().iloc[0]))
    p = s.rename(columns={
        "Product_ID_Clean": "SKU", "Nama_Produk": "nama", "Kategori": "kategori", "Harga_IDR": "harga",
        "Stok_Awal_Sintetis": "awal", "Total_Stock_In_Sintetis": "masuk", "Total_Stock_Out_Sintetis": "terjual",
        "Stok_Akhir_Sintetis": "stok", "Status_Stok": "status"})
    p = p[["SKU", "nama", "kategori", "harga", "awal", "masuk", "terjual", "stok", "status"]]
    return p.merge(ulasan, left_on="SKU", right_index=True)


def _isi(jenis, r):
    return {"low": lambda: f"stok {ribu(r.stok)} unit", "top": lambda: f"terjual {ribu(r.terjual)} unit",
            "rating_top": lambda: f"rating {des(r.rating)}", "murah": lambda: rp(r.harga), "mahal": lambda: rp(r.harga),
            "rekomendasi": lambda: f"{rp(r.harga)} | rating {des(r.rating)}"}[jenis]()


PEMBUKA = {"low": "produk dengan stok terendah", "top": "produk dengan penjualan tertinggi",
           "rating_top": "produk dengan rating terbaik", "murah": "produk termurah", "mahal": "produk termahal",
           "rekomendasi": "produk yang kami rekomendasikan"}


def tulis_daftar(k):
    """Bentuk jawaban untuk konteks daftar. Dipakai sebagai target training dan cadangan di aplikasi."""
    d, m = k["data"], re.search(r"CATATAN: diminta \d+, ditampilkan \d+ \((.+)\)\.", k["teks"])
    awal = f"Berikut {len(d)} {PEMBUKA[k['jenis']]}" + (f" ({m.group(1)})" if m else "") + ":"
    return awal + "\n" + "\n".join(f"{i}. {r.nama} ({_isi(k['jenis'], r).replace(' | ', ', ')})"
                                   for i, r in enumerate(d.itertuples(), 1))


def jumlah_tepat(jawaban, k):
    """False jika model menulis jumlah produk yang berbeda dari daftar di KONTEKS."""
    if k["jenis"] not in PEMBUKA or len(k["data"]) < 2:
        return True
    return len(re.findall(r"(?m)^\s*\d+\. ", jawaban)) == len(k["data"])


class Toko:
    def __init__(self, produk):
        self.p = produk.reset_index(drop=True)
        self.kategori = {k.lower(): k for k in self.p["kategori"].unique()}
        self.tok = [set(kata(n)) for n in self.p["nama"]]
        df = {}
        for ts in self.tok:
            for w in ts:
                df[w] = df.get(w, 0) + 1
        self.idf = {w: math.log(1 + len(self.p) / n) for w, n in df.items()}
        self.idf_baru = math.log(1 + len(self.p))

    # ---------- pencarian ----------
    def cari(self, tanya, batas=0.6):
        q = {w for w in kata(tanya) if w not in STOP and (len(w) > 1)}
        if not any(not w.isdigit() for w in q):  # "10 produk ..." bukan nama produk
            return self.p.head(0)
        total = sum(self.idf.get(w, self.idf_baru) for w in q)
        skor = [sum(self.idf[w] for w in q & ts) / total for ts in self.tok]
        maks = max(skor)
        if maks < batas:
            return self.p.head(0)
        h = self.p.assign(skor=skor, pj=[len(ts) for ts in self.tok])
        return h[h["skor"] >= maks - 1e-9].sort_values("pj", kind="stable")

    def _kategori(self, q):
        m = re.search(r"\bkategori\s+(.+)", q)
        if not m:
            return None
        ekor = m.group(1).strip(" ?.!")
        for k in sorted(self.kategori, key=len, reverse=True):
            if ekor.startswith(k):
                return self.kategori[k]
        for a, k in ALIAS.items():
            if ekor.startswith(a):
                return k if k.lower() in self.kategori else ""
        return None if kata(ekor) and kata(ekor)[0] in STOP else ""

    @staticmethod
    def _minta(q):
        """Jumlah produk yang diminta pelanggan, atau None jika tidak disebut."""
        m = JUMLAH.search(q)
        if not m:
            return None
        x = m.group(1) or m.group(2)
        return max(1, ANGKA.get(x) or int(x))

    # ---------- konteks ----------
    def konteks(self, tanya, sku_terakhir=None):
        """Return dict: jenis, teks, sku (produk yang sedang dibahas), data."""
        q = re.sub(r"\s+", " ", tanya.lower().replace("_", " ")).strip()
        polos = q.strip(" ?.!,")
        if SAPAAN.match(polos):
            return self._r("sapaan", "Pelanggan menyapa. Tidak ada data yang diminta.")
        if re.search(r"\b(stock ?in|sale)\b", q) and re.search(r"\b(beda\w*|perbeda\w*|jelaskan|arti\w*|maksud\w*|apa itu)\b", q):
            return self._r("definisi", "DEFINISI TRANSAKSI:\n- STOCK_IN: barang masuk (restock), menambah stok.\n"
                                       "- SALE: barang terjual ke pelanggan, mengurangi stok.")
        kat = self._kategori(q)
        if kat == "":
            return self._r("tidak_ditemukan", "Kategori yang ditanyakan tidak ada di katalog.")
        if kat:
            d = self.p[self.p["kategori"] == kat]
            daftar = self._daftar(q, d, f" DI KATEGORI {kat}") if (self._minta(q) or REKOM.search(q)) else None
            return daftar or self._blok_kategori(kat)
        if LAYANAN.search(q):
            return self._r("layanan", "Data pesanan, pembayaran, dan pengiriman tidak tersedia di sistem.")
        if REKOM.search(q):
            tanpa_jumlah = JUMLAH.sub(" ", q)
            if not any(w not in STOP and not w.isdigit() for w in kata(tanpa_jumlah)):
                return self._daftar(q, self.p, "")
            h = self.cari(tanpa_jumlah)
            if len(h):
                return self._daftar(q, h, " YANG COCOK")
            if self._minta(q):
                return self._r("tidak_ditemukan", "Produk yang ditanyakan tidak ada di katalog.")
        h = self.cari(q)
        if len(h):
            return self._blok_produk(h)
        sisa = [w for w in kata(q) if w not in STOP and not w.isdigit()]
        if not sisa:
            umum = self._umum(q)
            if umum:
                return umum
            if RUJUK.search(q):
                if sku_terakhir is not None and (self.p["SKU"] == sku_terakhir).any():
                    return self._blok_produk(self.p[self.p["SKU"] == sku_terakhir])
                return self._r("perlu_nama", "Belum ada produk yang sedang dibahas. Minta nama produknya.")
            if KATA_TOKO.search(q):
                return self._blok_toko()
        if KATA_TOKO.search(q):
            return self._r("tidak_ditemukan", "Produk yang ditanyakan tidak ada di katalog.")
        return self._r("luar_topik", "Pertanyaan tidak terkait data toko.")

    @staticmethod
    def _r(jenis, teks, sku=None, data=None):
        return {"jenis": jenis, "teks": teks, "sku": sku, "data": data}

    def _umum(self, q):
        daftar = self._daftar(q, self.p, "")
        if daftar:
            return daftar
        if RUJUK.search(q) and not re.search(r"\btoko\b|seluruh|semua", q):
            return None
        return self._blok_toko() if KATA_TOKO.search(q) else None

    def _daftar(self, q, d, cakupan):
        """Daftar berperingkat. Python yang memilih dan menghitung N produk, model tinggal menuliskannya."""
        minta = self._minta(q)
        if re.search(r"low stock|menipis|sedikit|hampir habis|stok terendah", q):
            jenis, bawaan, d = "low", 5, d[d["stok"] <= 10]
            judul = f"PRODUK LOW STOCK{cakupan} (stok <= 10 unit):\nJumlah seluruhnya: {ribu(len(d))} produk"
            urut, naik = ["stok", "nama"], [True, True]
        elif re.search(r"terlaris|laris|laku|penjualan (paling )?ter|terbanyak|(paling )?banyak (ter|di)jual|terjual (paling )?banyak|penjualan paling", q):
            jenis, bawaan = "top", 10 if "daftar" in q else 1
            judul = f"PENJUALAN TERTINGGI{cakupan} (transaksi SALE sintetis):"
            urut, naik = ["terjual", "nama"], [False, True]
        elif re.search(r"rating|ulasan|review", q) and re.search(r"terbaik|tertinggi|positif|bagus", q):
            jenis, bawaan = "rating_top", 1
            judul = f"RATING TERTINGGI{cakupan} (jika sama, diurutkan dari penjualan):"
            urut, naik = ["rating", "terjual", "nama"], [False, False, True]
        elif (minta or REKOM.search(q)) and re.search(r"termurah|paling murah", q):
            jenis, bawaan, judul = "murah", 3, f"HARGA TERMURAH{cakupan}:"
            urut, naik = ["harga", "nama"], [True, True]
        elif (minta or REKOM.search(q)) and re.search(r"termahal|paling mahal", q):
            jenis, bawaan, judul = "mahal", 3, f"HARGA TERMAHAL{cakupan}:"
            urut, naik = ["harga", "nama"], [False, True]
        elif REKOM.search(q):
            jenis, bawaan, d = "rekomendasi", 3, d[d["stok"] > 10]
            judul = f"REKOMENDASI PRODUK{cakupan} (rating tertinggi, lalu penjualan; stok tersedia):"
            urut, naik = ["rating", "terjual", "nama"], [False, False, True]
        else:
            return None
        top = d.sort_values(urut, ascending=naik).head(min(minta or bawaan, MAKS_DAFTAR))
        if top.empty:
            return self._r("tidak_ditemukan", f"Tidak ada produk yang memenuhi permintaan{cakupan.lower()}.")
        catatan = ""
        if minta and len(top) < minta:
            alasan = f"maksimal {MAKS_DAFTAR} per jawaban" if len(top) == MAKS_DAFTAR else "hanya itu yang tersedia"
            catatan = f"\nCATATAN: diminta {minta}, ditampilkan {len(top)} ({alasan})."
        baris = "\n".join(f"{i}. {r.nama} | {_isi(jenis, r)}" for i, r in enumerate(top.itertuples(), 1))
        return self._r(jenis, f"{judul}{catatan}\n{baris}", sku=top.iloc[0]["SKU"] if len(top) == 1 else None, data=top)

    def _ringkas(self, d):
        maks, mini = d.loc[d["harga"].idxmax()], d.loc[d["harga"].idxmin()]
        laris = d.sort_values(["terjual", "nama"], ascending=[False, True]).iloc[0]
        return {"n": len(d), "stok": d["stok"].sum(), "awal": d["awal"].sum(), "masuk": d["masuk"].sum(),
                "terjual": d["terjual"].sum(), "low": int((d["status"] == "Low Stock").sum()),
                "mon": int((d["status"] == "Perlu Monitoring").sum()), "aman": int((d["status"] == "Aman").sum()),
                "rata": d["harga"].mean(), "maks": maks, "min": mini, "laris": laris,
                "rating": d["rating"].mean(), "pos": d["pos"].sum(), "neg": d["neg"].sum()}

    def _teks_ringkas(self, r):
        return (f"Jumlah produk: {ribu(r['n'])}\n"
                f"Stok akhir: {ribu(r['stok'])} unit (awal {ribu(r['awal'])}, masuk {ribu(r['masuk'])}, terjual {ribu(r['terjual'])})\n"
                f"Status stok: Aman {ribu(r['aman'])}, Perlu Monitoring {ribu(r['mon'])}, Low Stock {ribu(r['low'])}\n"
                f"Harga rata-rata: {rp(r['rata'])}\n"
                f"Termahal: {r['maks']['nama']} | {rp(r['maks']['harga'])}\n"
                f"Termurah: {r['min']['nama']} | {rp(r['min']['harga'])}\n"
                f"Terlaris: {r['laris']['nama']} | terjual {ribu(r['laris']['terjual'])} unit\n"
                f"Rating rata-rata: {des(r['rating'])}\n"
                f"Sentimen ulasan: Positif {ribu(r['pos'])}, Negatif {ribu(r['neg'])}")

    def _blok_toko(self):
        r = self._ringkas(self.p)
        return self._r("toko", "DATA SELURUH TOKO:\n" + self._teks_ringkas(r), data=r)

    def _blok_kategori(self, kat):
        r = self._ringkas(self.p[self.p["kategori"] == kat])
        r["kategori"] = kat
        return self._r("kategori", f"DATA KATEGORI {kat}:\n" + self._teks_ringkas(r), data=r)

    def _blok_produk(self, h):
        tampil = h.head(3)
        baris = "\n".join(
            f"{i}. {r.nama} | SKU {r.SKU} | kategori {r.kategori} | harga {rp(r.harga)} | stok akhir {ribu(r.stok)} unit"
            f" | status {r.status} | terjual {ribu(r.terjual)} unit | rating {des(r.rating)}"
            f" | ulasan Positif {r.pos}, Negatif {r.neg} | emosi dominan {r.emosi}"
            for i, r in enumerate(tampil.itertuples(), 1))
        return self._r("produk", f"DATA PRODUK ({len(tampil)} dari {len(h)} yang cocok):\n{baris}",
                       sku=tampil.iloc[0]["SKU"], data=tampil)


def isi_user(teks_konteks, tanya):
    return f"KONTEKS:\n{teks_konteks}\n\nPERTANYAAN: {tanya}"


def siapkan(toko, tanya, sku_terakhir=None):
    """Dipakai aplikasi. Return (jawaban_langsung | None, messages, sku_terakhir_baru, konteks).

    Pertanyaan luar topik dijawab di sini tanpa memanggil model. Riwayat chat tidak
    dikirim: 'produk tersebut' sudah diterjemahkan menjadi data produk di KONTEKS.
    """
    k = toko.konteks(tanya, sku_terakhir)
    pesan = [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": isi_user(k["teks"], tanya)}]
    return (TOLAK if k["jenis"] == "luar_topik" else None), pesan, (k["sku"] or sku_terakhir), k