"""Satu-satunya pembuat konteks ShopAssist AI.

Dipakai oleh buat_dataset.py (training) DAN app.py (inference), supaya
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
dua empat enam tujuh delapan sembilan item macam buah halo hallo hai hi permisi tanya bertanya bantu pagi siang sore malam selamat minta kasihkan butuh pengen ingin
riwayat histori history terakhir kapan restock budget dana kisaran seharga rupiah idr beserta serta sekaligus""".split())

MAKS_DAFTAR = 10  # batas jumlah produk per jawaban
ANGKA = {"satu": 1, "dua": 2, "tiga": 3, "empat": 4, "lima": 5, "enam": 6, "tujuh": 7, "delapan": 8,
         "sembilan": 9, "sepuluh": 10}
_JML = r"(\d{1,3}|" + "|".join(ANGKA) + ")"
JUMLAH = re.compile(rf"\b{_JML}\s+(?:produk|barang|item|macam|buah|pilihan|rekomendasi|laptop|hp)\b"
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
# Nama kategori yang boleh disebut tanpa kata "kategori". "kamera" dan "laptop" tidak termasuk,
# karena pelanggan biasanya mencari barangnya, bukan seluruh aksesori di kategori itu.
ALIAS_POLOS = {a: k for a, k in ALIAS.items() if a not in {"kamera", "laptop", "hp"}}

# Katalog jarang menulis jenis barangnya ("Acer Aspire 3"), dan banyak aksesori memuat kata "laptop"/"hp".
JENIS_BARANG = {
    "laptop": ({"laptop", "notebook"}, re.compile(r"^(?:laptop (?!stand)|acer aspire)", re.I)),
    "hp": ({"hp", "handphone", "smartphone", "ponsel"}, re.compile(r"^(?:iphone|xiaomi redmi|samsung galaxy)", re.I)),
}
AKSESORI = set("""stand holder charger adaptor adapter tas casing case skin kipas cooler cooling coolpad meja rak lem
kotak pewarna tripod lensa cleaner cleaning pembersih microphone mic kabel braket flash gantungan obeng mount
tempat cover sarung baterai""".split())
SUPER = re.compile(r"\b(ter(?:murah|mahal|laris|tinggi|baik|banyak|rendah|sedikit)|paling (?:murah|mahal|laris|laku|bagus|banyak|sedikit)"
                   r"|low stock|menipis|hampir habis)\b")
BANDING = re.compile(r"\b(banding\w*|perbanding\w*|vs|versus|lebih (?:murah|mahal|laris|laku|bagus|baik)|(?:murah|mahal|bagus) mana)\b")
RIWAYAT = re.compile(r"\b(riwayat|histori|history|transaksi|(?:penjualan|terjual|restock|stok masuk) terakhir|kapan\b.*\b(?:terjual|dijual|restock)|terakhir (?:kali )?(?:terjual|restock|dijual))\b")
DAFTAR_KATEGORI = re.compile(r"\bkategori (?:produk |barang )?(?:nya )?(?:apa (?:saja|aja)|yang (?:ada|tersedia))\b"
                             r"|\b(?:daftar|semua|seluruh|berapa|jumlah|sebutkan|tampilkan) (?:semua |seluruh |jumlah |banyak )?kategori\b(?= *(?:$|[?.!]|produk|barang|yang (?:ada|tersedia)|di toko|di katalog))"
                             r"|\bapa (?:saja|aja) kategori")

_NOM = r"(rp\.?\s*)?(\d+(?:[.,]\d+)*)\s*(juta|jt|ribu|rb|k)?\b"
RENTANG = re.compile(rf"\b(antara\s+|dari\s+|harga\s+)?{_NOM}\s*(?:-|sampai|hingga|s/d|dan)\s*{_NOM}")
HARGA_MAKS = re.compile(rf"(?:\b(?:di ?bawah|kurang dari|tidak lebih dari|maks(?:imal|imum)?|max|under|budget(?:nya)?|dana)|<=?)\s*(?:harga\s+)?{_NOM}")
HARGA_MIN = re.compile(rf"(?:\b(?:di ?atas|lebih dari|minimal|minimum|min|mulai(?: dari)?)|>=?)\s*(?:harga\s+)?{_NOM}")


def _rupiah(angka, satuan):
    if satuan:
        return float(angka.replace(",", ".")) * (1e6 if satuan in ("juta", "jt") else 1e3) if angka.count(".") + angka.count(",") < 2 else 0
    return float(re.sub(r"[.,]", "", angka))


def baca_harga(q):
    """(min, maks, q tanpa frasa harga). Angka di bawah Rp1.000 diabaikan: itu jumlah stok, bukan harga."""
    lo = hi = None
    m = RENTANG.search(q)
    if m:
        _, rp1, a1, s1, rp2, a2, s2 = m.groups()
        x, y = _rupiah(a1, s1 or s2), _rupiah(a2, s2)
        if (m.group(1) or rp1 or rp2 or s2 in ("juta", "jt", "ribu", "rb")) and 0 < x < y and y >= 1000:
            lo, hi, q = x, y, q[:m.start()] + " " + q[m.end():]
    for pola, batas_atas in ((HARGA_MAKS, True), (HARGA_MIN, False)):
        m = pola.search(q)
        if m and (x := _rupiah(m.group(2), m.group(3))) >= 1000:
            lo, hi = (lo, x) if batas_atas else (x, hi)
            q = q[:m.start()] + " " + q[m.end():]
    return lo, hi, re.sub(r"\s+", " ", q).strip()


def teks_harga(lo, hi):
    if lo and hi:
        return f" HARGA {rp(lo)} SAMPAI {rp(hi)}"
    return f" HARGA MAKSIMAL {rp(hi)}" if hi else f" HARGA MINIMAL {rp(lo)}" if lo else ""


def tanpa_jumlah(q):
    """Buang angka jumlah ("3 laptop" -> "laptop") supaya tidak ikut dicari sebagai nama produk."""
    return JUMLAH.sub(lambda m: re.sub(rf"\b{_JML}\b", " ", m.group(0)), q)


def ribu(x):
    return f"{int(round(x)):,}".replace(",", ".")


def rp(x):
    return "Rp" + ribu(x)


def des(x):
    return f"{x:.2f}".replace(".", ",")


def kata(teks):
    # "128 Gb" dan "128GB" dianggap kata yang sama
    return re.findall(r"[a-z0-9]+", re.sub(r"\b(\d+)\s+(gb|tb|ml|kg|gr|mah)\b", r"\1\2", teks.lower()))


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


def muat_transaksi(folder):
    t = pd.read_csv(Path(folder) / "stock_transactions.csv", encoding="utf-8-sig",
                    usecols=["Transaction_ID", "Tanggal", "Product_ID", "Jenis_Transaksi", "Jumlah"])
    return t.sort_values(["Tanggal", "Transaction_ID"], ascending=False)


MINTA_DAFTAR = re.compile(r"\b(list|daftar|semua|seluruh|apa (?:saja|aja)|katalog)\b")
MINTA_TAMPIL = re.compile(r"\b(sebutkan|tampilkan|lihat|berikan|kasih)\b.*\b(produk|barang|item)\b")
RINGKASAN = re.compile(r"\b(total|jumlah\w*|rata|berapa|brp|ringkasan|sentimen\w*|ulasan\w*|status)\b")
BATAS_STOK = re.compile(r"\b(?:stok\w*|sisa\w*)\s+(?:yang\s+|akhir\s+|nya\s+)*(di ?bawah|kurang dari|maksimal|di ?atas|lebih dari|minimal)\s+(\d[\d.]*)(?:\s*(?:unit|buah|pcs))?")
PERINGKAT_KATEGORI = re.compile(r"\bkategori (?:produk |barang )?(?:apa |mana |yang |dengan |paling |ter(?!sebut|sedia|daftar))")

# Pertanyaan gabungan: "penjualan tertinggi dan harganya" butuh data selain yang dipakai untuk mengurutkan.
ATRIBUT = {
    "harga": (re.compile(r"\bharga\w*"), lambda r: f"harga {rp(r.harga)}", {"murah", "mahal", "harga", "rekomendasi", "daftar"}),
    "stok": (re.compile(r"\b(?:stok\w*|sisa\w*)"), lambda r: f"stok {ribu(r.stok)} unit", {"low", "stok_top", "daftar"}),
    "terjual": (re.compile(r"\b(?:terjual|penjualan\w*)"), lambda r: f"terjual {ribu(r.terjual)} unit", {"top"}),
    "rating": (re.compile(r"\brating\w*"), lambda r: f"rating {des(r.rating)}", {"rating_top", "rekomendasi"}),
    "ulasan": (re.compile(r"\b(?:ulasan\w*|review\w*|sentimen\w*)"), lambda r: f"ulasan Positif {r.pos}, Negatif {r.neg}", set()),
}


def atribut_diminta(q, jenis=None):
    return [a for a, (pola, _, bawaan) in ATRIBUT.items() if pola.search(q) and jenis not in bawaan]


def _isi(jenis, r, tambahan=()):
    return " | ".join([_isi_pokok(jenis, r)] + [ATRIBUT[a][1](r) for a in tambahan])


def _isi_pokok(jenis, r):
    if jenis == "kategori_top":
        return r.isi
    return {"daftar": lambda: f"{rp(r.harga)} | stok {ribu(r.stok)} unit", "low": lambda: f"stok {ribu(r.stok)} unit", "stok_top": lambda: f"stok {ribu(r.stok)} unit", "top": lambda: f"terjual {ribu(r.terjual)} unit",
            "rating_top": lambda: f"rating {des(r.rating)}", "murah": lambda: rp(r.harga), "mahal": lambda: rp(r.harga),
            "harga": lambda: rp(r.harga), "rekomendasi": lambda: f"{rp(r.harga)} | rating {des(r.rating)}"}[jenis]()


PEMBUKA = {"daftar": "produk", "kategori_top": "kategori teratas", "low": "produk dengan stok terendah", "stok_top": "produk dengan stok terbanyak", "top": "produk dengan penjualan tertinggi",
           "rating_top": "produk dengan rating terbaik", "murah": "produk termurah", "mahal": "produk termahal",
           "harga": "produk sesuai kisaran harga",
           "rekomendasi": "produk yang kami rekomendasikan"}


def tulis_daftar(k):
    """Bentuk jawaban untuk konteks daftar. Dipakai sebagai target training dan cadangan di aplikasi."""
    d, m = k["data"], re.search(r"CATATAN: diminta \d+, ditampilkan \d+ \((.+)\)\.", k["teks"])
    if k["jenis"] == "daftar" and len(k["semua"]) == 1:
        return f"Ada 1 produk{k['cakupan'].lower()}: {d.iloc[0]['nama']} ({_isi('daftar', next(d.itertuples()), k['tambahan']).replace(' | ', ', ')})."
    if len(d) == 1:
        r = next(d.itertuples())
        return f"{k.get('pembuka', PEMBUKA[k['jenis']]).capitalize()} adalah {r.nama} ({_isi(k['jenis'], r, k.get('tambahan', ())).replace(' | ', ', ')})."
    if k["jenis"] == "daftar":
        return f"Berikut {len(d)} dari {ribu(len(k['semua']))} produk{k['cakupan'].lower()}:\n" + "\n".join(
            f"{i}. {r.nama} ({_isi('daftar', r, k['tambahan']).replace(' | ', ', ')})" for i, r in enumerate(d.itertuples(), 1))
    awal = f"Berikut {len(d)} {k.get('pembuka', PEMBUKA[k['jenis']])}" + (f" ({m.group(1)})" if m else "") + ":"
    return awal + "\n" + "\n".join(f"{i}. {r.nama} ({_isi(k['jenis'], r, k.get('tambahan', ())).replace(' | ', ', ')})"
                                   for i, r in enumerate(d.itertuples(), 1)) + _sisa_daftar(k)


def _sisa_daftar(k):
    m = re.search(r"Jumlah seluruhnya: ([\d.]+) produk", k["teks"]) if k["jenis"] == "harga" else None
    return f"\nTotal ada {m.group(1)} produk yang sesuai." if m and m.group(1) != str(len(k["data"])) else ""


def tulis_banding(k):
    """Bentuk jawaban untuk konteks perbandingan (target training)."""
    baris = "\n".join(f"{i}. {r.nama}: harga {rp(r.harga)}, stok {ribu(r.stok)} unit, terjual {ribu(r.terjual)} unit, rating {des(r.rating)}"
                      for i, r in enumerate(k["data"].itertuples(), 1))
    m = re.search(r"Paling murah: (.+) \| ", k["teks"])
    return f"Berikut perbandingannya:\n{baris}\n" + (f"Yang paling murah adalah {m.group(1)}." if m else "Harganya sama.")


def gabungan_lengkap(jawaban, k):
    """False jika ada data yang ditanyakan (misalnya harga) tetapi tidak ditulis model."""
    if not k.get("tambahan") and k["jenis"] not in ("daftar", "kategori_top"):
        return True
    angka = lambda t: re.findall(r"\d+(?:[.,]\d+)*", t)
    return all(set(angka(_isi(k["jenis"], r, k.get("tambahan", ())))) <= set(angka(jawaban.replace(r.nama, " "))) for r in k["data"].itertuples())


def banding_tepat(jawaban, k):
    """False jika model salah menyebut produk termurah. Python yang menentukan produknya, bukan model."""
    if k["jenis"] != "banding":
        return True
    akhir = lambda t: t.strip().splitlines()[-1].strip().lower() if t.strip() else ""
    return akhir(jawaban) == akhir(tulis_banding(k))


def jumlah_tepat(jawaban, k):
    """False jika model menulis jumlah produk yang berbeda dari daftar di KONTEKS."""
    if k["jenis"] not in PEMBUKA or len(k["data"]) < 2:
        return True
    return len(re.findall(r"(?m)^\s*\d+\. ", jawaban)) == len(k["data"])


class Toko:
    def __init__(self, produk, transaksi=None):
        self.transaksi = transaksi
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

    def _kategori_polos(self, sisa):
        """'berapa stok elektronik?' -> Electronics, hanya jika tidak ada kata lain yang mempersempit."""
        frasa = " ".join(sisa)
        if frasa in ALIAS_POLOS and ALIAS_POLOS[frasa].lower() in self.kategori:
            return ALIAS_POLOS[frasa]
        return next((k for k in self.kategori.values() if kata(k) == sisa), None)

    def _jenis_barang(self, sisa):
        for sinonim, pola in JENIS_BARANG.values():
            if sinonim & set(sisa):
                return self.p[self.p["nama"].str.contains(pola)], not set(sisa) - sinonim
        return None, False

    def _barang_merek(self, sisa):
        """'laptop acer' -> Acer Aspire, yang namanya tidak memuat kata "laptop"."""
        barang, persis = self._jenis_barang(sisa)
        if barang is None or persis or AKSESORI & set(sisa):
            return self.p.head(0)
        lain = set(sisa) - set().union(*(s for s, _ in JENIS_BARANG.values()))
        return barang[[lain <= set(kata(n)) for n in barang["nama"]]]

    def _lingkup(self, q):
        """(data, cakupan) untuk daftar: seluruh toko, satu kategori, atau produk yang cocok. None jika tidak ada."""
        q = tanpa_jumlah(q)
        sisa = [w for w in kata(q) if w not in STOP and not w.isdigit()]
        if not sisa:
            return self.p, ""
        kat = self._kategori_polos(sisa)
        if kat:
            return self.p[self.p["kategori"] == kat], f" DI KATEGORI {kat}"
        barang, persis = self._jenis_barang(sisa)
        if persis:
            return (barang, " YANG COCOK") if len(barang) else None
        merek = self._barang_merek(sisa)
        if len(merek):
            return merek, " YANG COCOK"
        h = self.cari(q)
        if barang is not None and not AKSESORI & set(sisa):
            h = h[h["SKU"].isin(barang["SKU"])]  # "laptop asus" jangan dijawab dengan charger
        elif len(h):
            utama = h[[not self._aksesori(n, sisa) for n in h["nama"]]]
            h = utama if len(utama) else h
        return (h, " YANG COCOK") if len(h) else None

    @staticmethod
    def _aksesori(nama, sisa):
        """True untuk 'Rak Sepatu' saat yang dicari 'sepatu': kata aksesori muncul sebelum kata yang dicari."""
        t = kata(nama)
        awal = next((i for i, w in enumerate(t) if w in sisa), 0)
        return bool((AKSESORI - set(sisa)) & set(t[:awal]))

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
        m = re.search(r"\bsku\s?(\d{5})\b", q)
        if m and (self.p["SKU"] == f"SKU{m.group(1)}").any():
            d = self.p[self.p["SKU"] == f"SKU{m.group(1)}"]
            return self._blok_riwayat(d) if RIWAYAT.search(q) else self._blok_produk(d)
        if PERINGKAT_KATEGORI.search(q) and SUPER.search(q):
            return self._peringkat_kategori(q)
        m = BATAS_STOK.search(q)
        if m:
            return self._batas_stok(q[:m.start()] + " " + q[m.end():], m.group(1), m.group(2))
        if DAFTAR_KATEGORI.search(q) and not SUPER.search(q):
            return self._blok_daftar_kategori()
        khusus = self._banding(q) or self._riwayat(q, sku_terakhir)
        if khusus:
            return khusus
        lo, hi, qh = baca_harga(q)
        if lo or hi:
            return self._kisaran_harga(qh, lo, hi)
        kat = self._kategori(q)
        if kat == "":
            return self._r("tidak_ditemukan", "Kategori yang ditanyakan tidak ada di katalog.")
        if kat:
            d = self.p[self.p["kategori"] == kat]
            daftar = self._daftar(q, d, f" DI KATEGORI {kat}") if (self._minta(q) or REKOM.search(q)) else self._gabungan(q, d, f" DI KATEGORI {kat}")
            if not daftar and not SUPER.search(q) and not RINGKASAN.search(q) and (
                    self._minta(q) or MINTA_DAFTAR.search(q) or MINTA_TAMPIL.search(q)):
                daftar = self._daftar_produk(q, d, f" DI KATEGORI {kat}")
            return daftar or self._blok_kategori(kat)
        if LAYANAN.search(q):
            return self._r("layanan", "Data pesanan, pembayaran, dan pengiriman tidak tersedia di sistem.")
        if REKOM.search(q):
            lingkup = self._lingkup(q)
            if lingkup:
                return self._daftar(q, *lingkup)
            if self._minta(q):
                return self._r("tidak_ditemukan", "Produk yang ditanyakan tidak ada di katalog.")
        h = self.cari(q)
        sisa = [w for w in kata(q) if w not in STOP and not w.isdigit()]
        m = SUPER.search(q)
        if sisa and m and not (len(h) and set(kata(m.group(0))) <= set(kata(h.iloc[0]["nama"]))):  # "laptop termurah", "mouse terlaris"
            lingkup = self._lingkup(q)
            daftar = lingkup and self._daftar(q, *lingkup, paksa=True)
            if daftar:
                return daftar
            if self._jenis_barang(sisa)[0] is not None and not AKSESORI & set(sisa):  # "laptop asus termurah"
                return self._r("tidak_ditemukan", "Produk yang ditanyakan tidak ada di katalog.")
        if not m and not RINGKASAN.search(q) and (self._minta(q) or MINTA_DAFTAR.search(q)
                                                  or not sisa and MINTA_TAMPIL.search(q)) and not RUJUK.search(q):  # "daftar mouse"
            lingkup = self._lingkup(q)
            if lingkup and (sisa or re.search(r"\b(produk|barang|katalog|item)\b", q)) and not self._umum(q, ringkas=False):
                return self._daftar_produk(q, *lingkup)
        kat = self._kategori_polos(sisa) if sisa else None
        if kat:
            return self._blok_kategori(kat)
        barang, persis = self._jenis_barang(sisa)
        barang = barang if persis else self._barang_merek(sisa)
        if barang is not None and len(barang):
            return self._blok_produk(barang)
        if len(h):
            return self._blok_produk(h)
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

    def _kisaran_harga(self, q, lo, hi):
        kat = self._kategori(q)
        if kat == "":
            return self._r("tidak_ditemukan", "Kategori yang ditanyakan tidak ada di katalog.")
        lingkup = (self.p[self.p["kategori"] == kat], f" DI KATEGORI {kat}") if kat else self._lingkup(q)
        if lingkup is None:
            return self._r("tidak_ditemukan", "Produk yang ditanyakan tidak ada di katalog.")
        d, cakupan = lingkup
        d = d[(d["harga"] >= (lo or 0)) & (d["harga"] <= (hi or math.inf))]
        return self._daftar(q, d, cakupan + teks_harga(lo, hi), paksa=True, kisaran=True)

    def _banding(self, q):
        if not BANDING.search(q):
            return None
        bagian = re.split(r"\s+(?:dan|atau|dengan|sama|vs|versus)\s+|,", BANDING.sub(lambda m: " vs " if m.group(0) in ("vs", "versus") else " ", q))
        bagian = [b for b in bagian if any(w not in STOP and w not in {"antara", "lebih"} for w in kata(b))]
        if len(bagian) < 2:
            return None
        ketemu, hilang = [], []
        for b in bagian:
            h = self.cari(re.sub(r"\b(antara|lebih)\b", " ", b)).head(2)
            ketemu.append(h) if len(h) else hilang.append(b.strip(" ?.!"))
        if not ketemu:
            return None
        d = pd.concat(ketemu).drop_duplicates("SKU").head(4)
        if len(d) < 2:
            return None if not hilang else self._r(
                "produk", self._blok_produk(d)["teks"] + "\nTIDAK DITEMUKAN: " + ", ".join(hilang), d.iloc[0]["SKU"], d)
        murah = d[d["harga"] == d["harga"].min()]
        teks = "PERBANDINGAN PRODUK:\n" + self._baris_produk(d)
        if len(murah) == 1:
            teks += f"\nPaling murah: {murah.iloc[0]['nama']} | {rp(murah.iloc[0]['harga'])}"
        if hilang:
            teks += "\nTIDAK DITEMUKAN: " + ", ".join(hilang)
        return self._r("banding", teks, data=d)

    def _riwayat(self, q, sku_terakhir):
        if self.transaksi is None or not RIWAYAT.search(q):
            return None
        h = self.cari(q)
        if len(h):
            return self._blok_riwayat(h.head(1))
        if not re.search(r"\btoko\b|seluruh|semua|total", q) and (self.p["SKU"] == sku_terakhir).any() and not any(w not in STOP for w in kata(q)):
            return self._blok_riwayat(self.p[self.p["SKU"] == sku_terakhir])
        return None

    def _blok_riwayat(self, d):
        if self.transaksi is None:
            return self._blok_produk(d)
        r = next(d.itertuples())
        t = self.transaksi[self.transaksi["Product_ID"] == r.SKU]
        jual, masuk = (t[t["Jenis_Transaksi"] == j] for j in ("SALE", "STOCK_IN"))
        baris = "\n".join(f"- {x.Tanggal} | {x.Jenis_Transaksi} | {ribu(x.Jumlah)} unit" for x in t.head(5).itertuples())
        return self._r("riwayat", f"RIWAYAT TRANSAKSI {r.nama} | SKU {r.SKU}:\n"
                       f"SALE: {ribu(len(jual))} transaksi, {ribu(jual['Jumlah'].sum())} unit\n"
                       f"STOCK_IN: {ribu(len(masuk))} transaksi, {ribu(masuk['Jumlah'].sum())} unit\n"
                       f"Stok akhir: {ribu(r.stok)} unit\n{min(5, len(t))} transaksi terakhir:\n{baris}", sku=r.SKU, data=t.head(5))

    def _blok_daftar_kategori(self):
        nama = sorted(self.kategori.values())
        return self._r("daftar_kategori", f"KATEGORI DI TOKO ({len(nama)} kategori):\n" + "; ".join(nama), data=nama)

    @staticmethod
    def _r(jenis, teks, sku=None, data=None):
        return {"jenis": jenis, "teks": teks, "sku": sku, "data": data}

    def _gabungan(self, q, d, cakupan):
        """'produk termahal dan stoknya': ringkasan tidak memuat stok produk itu, jadi pakai daftar."""
        if not SUPER.search(q) or re.search(r"\b(total|rata|jumlah)\b", q):
            return None
        k = self._daftar(q, d, cakupan, paksa=True)
        return k if k and k.get("tambahan") else None

    def _daftar_produk(self, q, d, cakupan, urut="terjual", naik=False):
        """Daftar biasa. Model menulis maksimal MAKS_DAFTAR produk; aplikasi menampilkan k["semua"] sebagai tabel."""
        if d.empty:
            return self._r("tidak_ditemukan", f"Tidak ada PRODUK{cakupan}.")
        semua = d.sort_values([urut, "nama"], ascending=[naik, True])
        top, tambahan = semua.head(min(self._minta(q) or MAKS_DAFTAR, MAKS_DAFTAR)), atribut_diminta(q, "daftar")
        baris = "\n".join(f"{i}. {r.nama} | {_isi('daftar', r, tambahan)}" for i, r in enumerate(top.itertuples(), 1))
        k = self._r("daftar", f"PRODUK{cakupan}:\nDitampilkan {len(top)} dari {ribu(len(semua))} produk\n{baris}",
                    sku=top.iloc[0]["SKU"] if len(top) == 1 else None, data=top)
        return k | {"semua": semua, "tambahan": tambahan, "cakupan": cakupan}

    def _batas_stok(self, q, operator, angka):
        n = int(angka.replace(".", ""))
        kat = self._kategori(q)
        lingkup = (self.p[self.p["kategori"] == kat], f" DI KATEGORI {kat}") if kat else None if kat == "" else self._lingkup(q)
        if lingkup is None:
            return self._r("tidak_ditemukan", "Produk yang ditanyakan tidak ada di katalog.")
        d, cakupan = lingkup
        s = d["stok"]
        bawah = operator.replace(" ", "") in ("dibawah", "kurangdari", "maksimal")
        pilih = {"maksimal": s <= n, "minimal": s >= n}.get(operator, s < n if bawah else s > n)
        return self._daftar_produk(q, d[pilih], f"{cakupan} DENGAN STOK {operator.upper()} {ribu(n)} UNIT", "stok", bawah)

    def _peringkat_kategori(self, q):
        g = self.p.groupby("kategori").agg(terjual=("terjual", "sum"), stok=("stok", "sum"), n=("SKU", "size"),
                                           rating=("rating", "mean"), harga=("harga", "mean")).reset_index()
        kolom, isi, judul = next((v for pola, *v in (
            (r"rating|bagus|terbaik", "rating", lambda x: f"rating rata-rata {des(x)}", "RATING RATA-RATA"),
            (r"mahal|murah|harga", "harga", lambda x: f"harga rata-rata {rp(x)}", "HARGA RATA-RATA"),
            (r"stok|menipis|habis|low", "stok", lambda x: f"stok {ribu(x)} unit", "TOTAL STOK"),
            (r"(produk|barang)\w* (?:paling |ter)|jumlah produk", "n", lambda x: f"{ribu(x)} produk", "JUMLAH PRODUK"),
        ) if re.search(pola, q)), ("terjual", lambda x: f"terjual {ribu(x)} unit", "TOTAL PENJUALAN"))
        naik = bool(re.search(r"murah|rendah|sedikit|menipis|habis|low", q))
        m = re.search(rf"\b{_JML}\s+kategori", q)
        n = min(ANGKA.get(m.group(1)) or int(m.group(1)), MAKS_DAFTAR) if m else 1
        top = g.sort_values([kolom, "kategori"], ascending=[naik, True]).head(max(n, 1))
        top = top.assign(nama=top["kategori"], isi=[isi(x) for x in top[kolom]])
        baris = "\n".join(f"{i}. {r.nama} | {r.isi}" for i, r in enumerate(top.itertuples(), 1))
        return self._r("kategori_top", f"KATEGORI DENGAN {judul} {'TERENDAH' if naik else 'TERTINGGI'}:\n{baris}", data=top) | {
            "pembuka": f"kategori dengan {judul.lower()} {'terendah' if naik else 'tertinggi'}"}

    def _umum(self, q, ringkas=True):
        daftar = self._daftar(q, self.p, "") or self._gabungan(q, self.p, "")
        if daftar:
            return daftar
        if RUJUK.search(q) and not re.search(r"\btoko\b|seluruh|semua", q):
            return None
        return self._blok_toko() if ringkas and KATA_TOKO.search(q) else None

    def _daftar(self, q, d, cakupan, paksa=False, kisaran=False):
        """Daftar berperingkat. Python yang memilih dan menghitung N produk, model tinggal menuliskannya."""
        minta = self._minta(q)
        satu = 1 if paksa and not REKOM.search(q) else 3
        if re.search(r"low stock|menipis|sedikit|hampir habis|stok terendah", q):
            jenis, bawaan, d = "low", 5, d[d["stok"] <= 10]
            judul = f"PRODUK LOW STOCK{cakupan} (stok <= 10 unit):\nJumlah seluruhnya: {ribu(len(d))} produk"
            urut, naik = ["stok", "nama"], [True, True]
        elif re.search(r"stok\w* (?:akhir )?(?:paling |ter)(?:banyak|tinggi)", q):
            jenis, bawaan, judul = "stok_top", 1, f"STOK TERBANYAK{cakupan}:"
            urut, naik = ["stok", "nama"], [False, True]
        elif re.search(r"terlaris|laris|laku|penjualan (paling )?ter|terbanyak|(paling )?banyak (ter|di)jual|terjual (paling )?banyak|penjualan paling", q):
            jenis, bawaan = "top", 10 if "daftar" in q else 1
            judul = f"PENJUALAN TERTINGGI{cakupan} (transaksi SALE sintetis):"
            urut, naik = ["terjual", "nama"], [False, True]
        elif re.search(r"rating|ulasan|review", q) and re.search(r"terbaik|tertinggi|positif|bagus", q):
            jenis, bawaan = "rating_top", 1
            judul = f"RATING TERTINGGI{cakupan} (jika sama, diurutkan dari penjualan):"
            urut, naik = ["rating", "terjual", "nama"], [False, False, True]
        elif (minta or paksa or REKOM.search(q)) and re.search(r"termurah|paling murah", q):
            jenis, bawaan, judul = "murah", satu, f"HARGA TERMURAH{cakupan}:"
            urut, naik = ["harga", "nama"], [True, True]
        elif (minta or paksa or REKOM.search(q)) and re.search(r"termahal|paling mahal", q):
            jenis, bawaan, judul = "mahal", satu, f"HARGA TERMAHAL{cakupan}:"
            urut, naik = ["harga", "nama"], [False, True]
        elif REKOM.search(q):
            jenis, bawaan, d = "rekomendasi", 3, d[d["stok"] > 10]
            judul = f"REKOMENDASI PRODUK{cakupan} (rating tertinggi, lalu penjualan; stok tersedia):"
            urut, naik = ["rating", "terjual", "nama"], [False, False, True]
        elif kisaran:
            jenis, bawaan, judul = "harga", 5, f"PRODUK{cakupan}:\nJumlah seluruhnya: {ribu(len(d))} produk"
            urut, naik = ["harga", "nama"], [True, True]
        else:
            return None
        top = d.sort_values(urut, ascending=naik).head(min(minta or bawaan, MAKS_DAFTAR))
        if top.empty:
            return self._r("tidak_ditemukan", f"Tidak ada PRODUK{cakupan}.")
        catatan = ""
        if minta and len(top) < minta:
            alasan = f"maksimal {MAKS_DAFTAR} per jawaban" if len(top) == MAKS_DAFTAR else "hanya itu yang tersedia"
            catatan = f"\nCATATAN: diminta {minta}, ditampilkan {len(top)} ({alasan})."
        tambahan = atribut_diminta(q, jenis)
        baris = "\n".join(f"{i}. {r.nama} | {_isi(jenis, r, tambahan)}" for i, r in enumerate(top.itertuples(), 1))
        return self._r(jenis, f"{judul}{catatan}\n{baris}", sku=top.iloc[0]["SKU"] if len(top) == 1 else None, data=top) | {"tambahan": tambahan}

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
        return self._r("produk", f"DATA PRODUK ({len(tampil)} dari {len(h)} yang cocok):\n{self._baris_produk(tampil)}",
                       sku=tampil.iloc[0]["SKU"], data=tampil)

    @staticmethod
    def _baris_produk(d):
        return "\n".join(
            f"{i}. {r.nama} | SKU {r.SKU} | kategori {r.kategori} | harga {rp(r.harga)} | stok akhir {ribu(r.stok)} unit"
            f" | status {r.status} | terjual {ribu(r.terjual)} unit | rating {des(r.rating)}"
            f" | ulasan Positif {r.pos}, Negatif {r.neg} | emosi dominan {r.emosi}"
            for i, r in enumerate(d.itertuples(), 1))


def isi_user(teks_konteks, tanya):
    return f"KONTEKS:\n{teks_konteks}\n\nPERTANYAAN: {tanya}"


def siapkan(toko, tanya, sku_terakhir=None):
    """Dipakai aplikasi. Return (jawaban_langsung | None, messages, sku_terakhir_baru, konteks).

    Pertanyaan luar topik, daftar produk biasa, dan peringkat kategori dijawab di sini tanpa memanggil model. Riwayat chat tidak
    dikirim: 'produk tersebut' sudah diterjemahkan menjadi data produk di KONTEKS.
    """
    k = toko.konteks(tanya, sku_terakhir)
    pesan = [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": isi_user(k["teks"], tanya)}]
    # "daftar" dan "kategori_top" tidak ada di data training v2, jadi ditulis langsung dari data toko.
    langsung = TOLAK if k["jenis"] == "luar_topik" else tulis_daftar(k) if k["jenis"] in ("daftar", "kategori_top") else None
    return langsung, pesan, (k["sku"] or sku_terakhir), k