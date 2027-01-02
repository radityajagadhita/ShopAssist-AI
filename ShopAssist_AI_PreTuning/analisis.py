"""Pertanyaan analisis yang tidak ada di data training v2, dihitung dan ditulis langsung dari dataset.

Alurnya: baca periode, filter, cakupan (toko / kategori / jenis barang / produk), dan ukuran dari pertanyaan,
lalu hitung dengan pandas. Kalau pertanyaannya sudah dikuasai model (konteks.py), jawab() mengembalikan None.
"""
import re
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from konteks import (ALIAS_POLOS, ANGKA, BANDING, KATA_TOKO, LAYANAN, MAKS_DAFTAR, REKOM, RIWAYAT, RUJUK, STOP, baca_harga, des, kata, ribu, rp,
                     siapkan, tanpa_jumlah, teks_harga)

BULAN = {b: i for i, b in enumerate("januari februari maret april mei juni juli agustus september oktober november desember".split(), 1)}
SINGKAT = {"jan": 1, "feb": 2, "apr": 4, "jun": 6, "jul": 7, "agu": 8, "agt": 8, "sep": 9, "sept": 9, "okt": 10, "nov": 11, "des": 12}
NAMA_BULAN = {i: b.capitalize() for b, i in BULAN.items()}
_BLN = "|".join(list(BULAN) + sorted(SINGKAT, key=len, reverse=True))
_TGL = rf"(?:(\d{{1,2}})\s+({_BLN})(?:\s+(20\d\d))?|(20\d\d)-(\d\d)-(\d\d)|(\d{{1,2}})[/-](\d{{1,2}})[/-](20\d\d))"
_N = r"(\d{1,3}|" + "|".join(ANGKA) + ")"
URUTAN = {"kedua": 2, "ketiga": 3, "keempat": 4, "kelima": 5, "keenam": 6, "ketujuh": 7, "kedelapan": 8, "kesembilan": 9, "kesepuluh": 10}
EMOSI = {"Anger": r"marah|anger", "Fear": r"takut|cemas|khawatir|fear", "Happy": r"senang|bahagia|gembira|happy",
         "Love": r"cinta|love", "Sadness": r"sedih|kecewa|sadness"}
NAMA_EMOSI = {"Anger": "Anger (marah)", "Fear": "Fear (takut/khawatir)", "Happy": "Happy (senang)", "Love": "Love (cinta)", "Sadness": "Sadness (sedih/kecewa)"}

WAKTU_JUAL = re.compile(r"\b(penjualan\w*|terjual|menjual|laris|terlaris|laku|omzet|omset|pendapatan|pemasukan|transaksi|restock|direstock|masuk|dibeli|populer|terpopuler|tren|trend)\b")
NAIK = re.compile(r"\b(terendah|tersedikit|terkecil|terburuk|terjelek|paling (?:sedikit|rendah|kecil|buruk|jelek|jarang|sepi)|(?:tidak|kurang|gak|ga|nggak) (?:laku|laris|diminati)|termurah|paling murah|paling tidak (?:laku|laris))\b")
TURUN = re.compile(r"\b(tertinggi|terbanyak|terbesar|terbaik|terlaris|terlaku|terpopuler|terfavorit|termahal|paling (?:banyak|tinggi|besar|baik|bagus|laris|laku|populer|mahal|sering|ramai|diminati|disukai))\b")
HITUNG = re.compile(r"\b(?:ada (?:berapa|brp)|(?:berapa|brp) (?:banyak |jumlah |total |jenis |macam )?(?:produk|barang|item|sku|jenis|macam)|jumlah (?:produk|barang|item|jenis))\b(?! transaksi)")
ISI_ULASAN = re.compile(r"\b(kata (?:pelanggan|pembeli|orang|customer)|(?:contoh|isi|kutip\w*|bacakan|tampilkan|lihat|berikan|apa saja) (?:\w+ )?(?:ulasan|review|komentar|testimoni)\w*|komentar\w*|keluhan\w*|dikeluhkan|testimoni|pendapat|isi nya|isinya)\b|\b(?:ulasan|review)\w* (?:positif|negatif|buruk|jelek|baik)\b")
TIDAK_ADA_DATA = re.compile(r"\b(diskon|promo|voucher|cashback|cicilan|cod|alamat|jam buka|buka jam|nomor (?:wa|whatsapp|telepon)|laba|keuntungan|profit|margin|modal|nama pembeli|nama pelanggan|supplier|pemasok|karyawan|pegawai)\b")
INFO_DATA = re.compile(r"\b(?:periode|rentang|cakupan|sumber|isi) data(?:set)?\b|\bdata(?:set)?(?: ini| toko| transaksi| penjualan| stok)*(?: dari| sampai)? (?:periode|kapan|tentang apa|berisi)\b|\bdataset\b")

# ukuran: (pola, kolom, format nilai)
unit = lambda x: f"{ribu(x)} unit"
UKURAN = [
    ("nilai_stok", r"nilai (?:total )?(?:stok|inventori|persediaan)|nilai (?:total )?barang", unit),
    ("omzet", r"omzet|omset|pendapatan|pemasukan|revenue|nilai (?:total )?(?:penjualan|transaksi)|total (?:uang|rupiah)", rp),
    ("transaksi", r"(?:jumlah|berapa|total|banyak|kali) (?:\w+ )?transaksi|transaksi (?:paling |ter)", lambda x: f"{ribu(x)} transaksi"),
    ("awal", r"stok awal", unit),
    ("masuk", r"restock|direstock|stok masuk|barang masuk|stock ?in|(?:di)?tambah stok", unit),
    ("neg", r"(?:ulasan|review|sentimen|komentar)\w* (?:\w+ )?negatif|keluhan\w*|dikeluhkan|negatif", lambda x: f"{ribu(x)} ulasan negatif"),
    ("pos", r"(?:ulasan|review|sentimen|komentar)\w* (?:\w+ )?positif|positif", lambda x: f"{ribu(x)} ulasan positif"),
    ("rating", r"rating\w*|disukai|terfavorit", lambda x: f"rating {des(x)}"),
    ("n_ulasan", r"ulasan\w*|review\w*|diulas", lambda x: f"{ribu(x)} ulasan"),
    ("stok", r"stok\w*|stock|sisa\w*|persediaan|inventori", unit),
    ("terjual", r"terjual|menjual|penjualan\w*|laris|terlaris|laku|dibeli|populer|terpopuler|diminati|tren|trend", lambda x: f"terjual {ribu(x)} unit"),
    ("harga", r"harga\w*|mahal|termahal|murah|termurah", rp),
]
FORMAT = {"n": lambda x: f"{ribu(x)} produk"} | {u: f for u, _, f in UKURAN} | {"nilai_stok": rp, "stok": lambda x: f"stok {unit(x)}", "masuk": lambda x: f"stok masuk {unit(x)}", "awal": lambda x: f"stok awal {unit(x)}"}
JUDUL = {"n": "jumlah produk", "nilai_stok": "nilai stok", "omzet": "omzet", "transaksi": "jumlah transaksi", "awal": "stok awal", "masuk": "stok masuk", "neg": "ulasan negatif",
         "pos": "ulasan positif", "rating": "rating", "n_ulasan": "jumlah ulasan", "stok": "stok", "terjual": "penjualan", "harga": "harga"}

_OP = r"(di ?bawah|kurang dari|tidak lebih dari|maksimal|di ?atas|lebih dari|minimal|sama dengan|tepat|=|>=?|<=?)"
SYARAT = {
    "rating": re.compile(rf"\brating\w*\s+(?:yang\s+|nya\s+)*{_OP}?\s*(\d(?:[.,]\d+)?)\b"),
    "terjual": re.compile(rf"\b(?:terjual|penjualan\w*|laku)\s+(?:yang\s+|nya\s+)*{_OP}\s*(\d[\d.]*)(?:\s*(?:unit|buah|pcs))?"),
    "stok": re.compile(rf"\b(?:stok\w*|sisa\w*)\s+(?:yang\s+|akhir\s+)*{_OP}\s*(\d[\d.]*)(?:\s*(?:unit|buah|pcs))?"),
    "neg": re.compile(rf"\b(?:ulasan|review)\w*\s+negatif\w*\s+{_OP}\s*(\d[\d.]*)"),
    "pos": re.compile(rf"\b(?:ulasan|review)\w*\s+positif\w*\s+{_OP}\s*(\d[\d.]*)"),
}
STATUS = [("yang belum pernah direstock", re.compile(r"\b(?:tidak|belum|gak|ga) pernah (?:di)?restock\b|\bbelum (?:di)?restock\b"), lambda d: d["masuk"] == 0),
          ("yang perlu direstock (stok 10 unit atau kurang)", re.compile(r"\b(?:perlu|harus|segera|butuh|wajib)(?: \w+)? (?:di)?restock\b"), lambda d: d["stok"] <= 10),
          ("yang stoknya habis", re.compile(r"\b(?:stok\w* (?:sudah |sedang |yang )?(?:habis|kosong|nol|0)|(?:habis|kosong) stok\w*|sold ?out|out of stock|sudah habis|yang habis|yang kosong)\b"), lambda d: d["stok"] == 0),
          ("berstatus Perlu Monitoring", re.compile(r"\b(?:perlu |status )?(?:di)?(?:monitoring|monitor|dipantau)\b"), lambda d: d["status"] == "Perlu Monitoring"),
          ("berstatus Aman", re.compile(r"\b(?:ber)?status\w* (?:stok )?aman\b|\bstok\w* aman\b"), lambda d: d["status"] == "Aman"),
          ("berstatus Low Stock", re.compile(r"\blow ?stock\b|\bstok\w* (?:\w+ )?(?:menipis|hampir habis)\b"), lambda d: d["status"] == "Low Stock")]

# kata perintah / ukuran yang bukan nama produk
BUANG = re.compile(r"\b(omzet\w*|omset\w*|pendapatan\w*|pemasukan\w*|revenue|nilai|persen\w*|persentase\w*|proporsi|tren\w*|trend|grafik|per (?:bulan|minggu|hari)|"
                   r"tiap (?:bulan|minggu|hari)|setiap (?:bulan|minggu|hari)|bulanan|mingguan|harian|periode|minggu|hari|tanggal|lokasi\w*|kota\w*|asal\w*|berasal|dikirim|pengirim|penjual\w*|keluhan\w*|"
                   r"dikeluhkan|komentar\w*|testimoni|pendapat\w*|contoh|isi|kutip\w*|bacakan|kata|seperti|bunyi\w*|nya|harus|segera|butuh|wajib|perlu|cukup|orang|buruk|jelek|tentang|naik|turun|meningkat|menurun|ke|performa|kinerja|hitung\w*|masing|dikali|semua|customer|pembeli|diulas|direstock|menjual|dibeli|populer|terpopuler|terfavorit|"
                   r"disukai|diminati|perkembangan|habis|kosong|monitoring|monitor|dipantau|kurang|terburuk|terjelek|terkecil|terbesar|tersedikit|jarang|besar|kecil|sepi|ramai|sering|"
                   r"selisih|beda\w*|perbedaan|pernah|kali|paling|tidak|yang|mempunyai|berapa|uang|rupiah|persediaan|keseluruhan|didapat|diperoleh|dihasilkan|jenis|macam|varian|nomor|urutan|"
                   r"kapan|mana|siapa|negatif|positif|marah|senang|sedih|kecewa|takut|bahagia|cinta|total|rata-rata|sku|kode|id|jual|menjual|punya|cari|carikan|tahun|sejauh|selama|pada|untuk|oleh|"
                   r"kontribusi|ukuran|urutan|peringkat|ranking|porsi|dibanding\w*|terhadap|detail\w*|info\w*|lengkap|spesifikasi|termasuk|masuk|restock|lebih|tepat|sama|dengan)\b")


def _angka(t):
    return ANGKA.get(t) or int(t)


def tgl(d):
    return f"{d.day} {NAMA_BULAN[d.month]} {d.year}"


def _bandingkan(seri, op, x):
    op = (op or "sama").replace(" ", "")
    if op in ("dibawah", "kurangdari", "<"):
        return seri < x
    if op in ("tidaklebihdari", "maksimal", "<="):
        return seri <= x
    if op in ("diatas", "lebihdari", ">"):
        return seri > x
    if op in ("minimal", ">="):
        return seri >= x
    return (seri - x).abs() < 0.005


class Analisis:
    def __init__(self, toko, folder, hari_ini=None):
        folder = Path(folder)
        self.toko, self._hari_ini = toko, hari_ini
        s = pd.read_csv(folder / "products_stock.csv", usecols=["Product_ID_Clean", "Product_ID_Asal"])
        u = pd.read_csv(folder / "rating_penjualan.csv")
        u["asal"] = [f"PRD{i:05d}" for i in range(1, len(u) + 1)]
        peta = s.assign(asal=s["Product_ID_Asal"].str.split(";")).explode("asal")[["Product_ID_Clean", "asal"]]
        u = peta.merge(u, on="asal")
        self.ulasan = u.rename(columns={"Product_ID_Clean": "SKU", "Customer Review": "teks", "Sentiment": "sentimen", "Emotion": "emosi",
                                        "Customer Rating": "bintang", "Location": "lokasi"})[["SKU", "teks", "sentimen", "emosi", "bintang", "lokasi"]]
        t = pd.read_csv(folder / "stock_transactions.csv", encoding="utf-8-sig",
                        usecols=["Tanggal", "Product_ID", "Jenis_Transaksi", "Jumlah", "Nilai_Transaksi_IDR"])
        t = t.rename(columns={"Product_ID": "SKU", "Jenis_Transaksi": "jenis", "Nilai_Transaksi_IDR": "nilai"})
        t["tanggal"] = pd.to_datetime(t["Tanggal"]).dt.date
        self.t = t
        self.awal_data, self.akhir_data = t["tanggal"].min(), t["tanggal"].max()
        jual = t[t["jenis"] == "SALE"]
        p = toko.p.copy()
        p["n_ulasan"] = p["pos"] + p["neg"]
        p["omzet"] = p["SKU"].map(jual.groupby("SKU")["nilai"].sum()).fillna(0)
        p["transaksi"] = p["SKU"].map(t.groupby("SKU").size()).fillna(0)
        p["nilai_stok"] = p["stok"] * p["harga"]
        self.p = p
        self.lokasi = sorted({re.sub(r"^(kota|kab\.?|kabupaten)\s+(adm\.?\s+)?", "", x.lower()).strip() for x in u["Location"].dropna()}
                             | {w for x in u["Location"].dropna() for w in x.lower().split() if w in {"jakarta", "tangerang", "bandung", "bekasi", "bogor"}},
                             key=len, reverse=True)

    # ---------- pembacaan pertanyaan ----------
    @property
    def hari_ini(self):
        return self._hari_ini or date.today()

    def periode(self, q):
        """(mulai, akhir, label, sisa pertanyaan) atau None."""
        def satu(m):
            g = m.groups()[-9:]
            try:
                if g[0]:
                    return date(int(g[2] or self.akhir_data.year), BULAN.get(g[1]) or SINGKAT[g[1]], int(g[0]))
                return date(int(g[3]), int(g[4]), int(g[5])) if g[3] else date(int(g[8]), int(g[7]), int(g[6]))
            except ValueError:
                return None

        def buang(m):
            return (q[:m.start()] + " " + q[m.end():]).strip()

        ts = list(re.finditer(rf"\b(?:tanggal |tgl )?{_TGL}\b", q))
        if len(ts) >= 2 and satu(ts[0]) and satu(ts[1]):
            a, b = sorted((satu(ts[0]), satu(ts[1])))
            return a, b, f"{tgl(a)} sampai {tgl(b)}", q[:ts[0].start()] + " " + q[ts[1].end():]
        if ts and satu(ts[0]):
            a = satu(ts[0])
            return a, a, tgl(a), buang(ts[0])
        m = re.search(rf"\b{_N} (hari|minggu|bulan) terakhir\b", q)
        if m:
            n = _angka(m.group(1)) * {"hari": 1, "minggu": 7, "bulan": 30}[m.group(2)]
            a = self.akhir_data - timedelta(days=n - 1)
            return a, self.akhir_data, f"{m.group(0)} dalam data ({tgl(a)} sampai {tgl(self.akhir_data)})", buang(m)
        h = self.hari_ini
        senin, awal_bulan = h - timedelta(days=h.weekday()), h.replace(day=1)
        for pola, a, b in ((r"hari ini", h, h), (r"kemarin", h - timedelta(1), h - timedelta(1)),
                           (r"minggu ini", senin, h), (r"minggu (?:lalu|kemarin)", senin - timedelta(7), senin - timedelta(1)),
                           (r"bulan ini", awal_bulan, h), (r"bulan (?:lalu|kemarin)", (awal_bulan - timedelta(1)).replace(day=1), awal_bulan - timedelta(1)),
                           (r"tahun ini", date(h.year, 1, 1), h), (r"tahun (?:lalu|kemarin)", date(h.year - 1, 1, 1), date(h.year - 1, 12, 31))):
            m = re.search(rf"\b{pola}\b", q)
            if m:
                return a, b, f"{m.group(0)} ({tgl(a)}{'' if a == b else ' sampai ' + tgl(b)})", buang(m)
        ms = list(re.finditer(rf"\b(?:di |pada )?(bulan )?({_BLN})(?: (20\d\d))?\b", q))
        ms = [m for m in ms if m.group(1) or m.group(2) in BULAN and m.group(2) != "mei" or m.group(3)]
        if ms:
            def batas(m):
                b = BULAN.get(m.group(2)) or SINGKAT[m.group(2)]
                a = date(int(m.group(3) or self.akhir_data.year), b, 1)
                return a, (a.replace(day=28) + timedelta(4)).replace(day=1) - timedelta(1)
            a, b = batas(ms[0])
            if len(ms) > 1 and re.search(r"\b(sampai|hingga|sd|s/d)\b", q[ms[0].end():ms[1].start()]):
                b = batas(ms[1])[1]
                return a, b, f"{NAMA_BULAN[a.month]} sampai {NAMA_BULAN[b.month]} {b.year}", q[:ms[0].start()] + " " + q[ms[1].end():]
            return a, b, f"{NAMA_BULAN[a.month]} {a.year}", buang(ms[0])
        m = re.search(r"\b(?:tahun )(20\d\d)\b", q)
        if m:
            y = int(m.group(1))
            return date(y, 1, 1), date(y, 12, 31), f"tahun {y}", buang(m)
        return None

    def saring(self, q, d):
        """Terapkan semua filter angka, status, dan lokasi. Return (data, daftar label, sisa pertanyaan)."""
        label = []
        m = re.search(rf"\b(?:omzet|omset|pendapatan)(?:\s?nya)?\s+(?:yang\s+)?{_OP}\s*((?:rp)?\s*[\d.,]+\s*(?:miliar|m|juta|jt|ribu|rb)?)\b", q)
        if m:
            a = re.search(r"([\d.,]+)\s*(\w*)", m.group(2))
            kali = {"miliar": 1e9, "m": 1e9, "juta": 1e6, "jt": 1e6, "ribu": 1e3, "rb": 1e3}.get(a.group(2))
            x = float(a.group(1).replace(",", ".")) * kali if kali else float(re.sub(r"[.,]", "", a.group(1)))
            d, q = d[_bandingkan(d["omzet"], m.group(1), x)], q[:m.start()] + " " + q[m.end():]
            label.append(f"dengan omzet {m.group(1)} {rp(x)}")
        lo, hi, qh = baca_harga(q)
        if lo or hi:
            d, q = d[(d["harga"] >= (lo or 0)) & (d["harga"] <= (hi or float("inf")))], qh
            label.append("dengan " + teks_harga(lo, hi).strip().lower().replace("rp", "Rp"))
        for kolom, pola in SYARAT.items():
            m = pola.search(q)
            if m:
                x = float(m.group(2).replace(",", ".")) if kolom == "rating" else int(m.group(2).replace(".", ""))
                d = d[_bandingkan(d[kolom], m.group(1), x)]
                label.append(f"dengan {JUDUL[kolom]} {m.group(1) or 'tepat'} {m.group(2)}")
                q = q[:m.start()] + " " + q[m.end():]
        for nama, pola, syarat in STATUS:
            m = pola.search(q)
            if m:
                d = d[syarat(d)]
                label.append(nama)
                q = pola.sub(" ", q)
                break
        m = re.search(r"\b(?:dari|di|asal|kota|lokasi|berlokasi di|berasal dari) (?:kota |kabupaten |kab )?(" + "|".join(map(re.escape, self.lokasi)) + r")\b", q)
        if m:
            sku = self.ulasan.loc[self.ulasan["lokasi"].str.lower().str.contains(m.group(1), regex=False, na=False), "SKU"]
            d = d[d["SKU"].isin(sku)]
            label.append(f"dari {m.group(1).title()}")
            q = q[:m.start()] + " " + q[m.end():]
        return d, label, q

    def cakupan(self, q, sku):
        """(SKU terpilih, label, macam) dengan macam toko/kategori/jenis/produk, atau None jika barangnya tidak ada."""
        t = self.toko
        kat = t._kategori(q)
        if kat == "":
            return None
        if kat:
            return t.p[t.p["kategori"] == kat], f"kategori {kat}", "kategori"
        m = re.search(r"\bsku\s?(\d{5})\b", q)
        if m:
            d = t.p[t.p["SKU"] == f"SKU{m.group(1)}"]
            return (d, d.iloc[0]["nama"], "produk") if len(d) else None
        q = re.sub(r"\b(" + "|".join(URUTAN) + r"|ke-?\s?\d{1,2})\b", " ", q)
        bersih = re.sub(r"\s+", " ", BUANG.sub(" ", tanpa_jumlah(q.replace("rata-rata", " "))))
        sisa = [w for w in kata(bersih) if w not in STOP and not w.isdigit()]
        if not sisa:
            if sku is not None and (RUJUK.search(q) or re.search(r"\bnya\b", q)) and not re.search(r"\b(toko|seluruh|semua|produk yang|barang yang)\b", q):
                d = t.p[t.p["SKU"] == sku]
                return d, d.iloc[0]["nama"], "produk"
            return t.p, "seluruh toko", "toko"
        h = t._lingkup(bersih)
        if h is None:
            return None
        d, teks = h
        if "KATEGORI" in teks:
            return d, f"kategori {d.iloc[0]['kategori']}", "kategori"
        if len(d) == 1:
            return d, d.iloc[0]["nama"], "produk"
        return d, f"\"{' '.join(sisa)}\" ({len(d)} produk)", "jenis"

    @staticmethod
    def ukuran(q):
        return next((u for u, pola, _ in UKURAN if re.search(rf"\b(?:{pola})\b", q)), None)

    def hitung_periode(self, a, b, d=None):
        """Tabel produk dengan terjual/omzet/transaksi/masuk khusus periode itu."""
        t = self.t[(self.t["tanggal"] >= a) & (self.t["tanggal"] <= b)]
        jual, masuk = t[t["jenis"] == "SALE"].groupby("SKU"), t[t["jenis"] == "STOCK_IN"].groupby("SKU")
        p = (self.p if d is None else self.p[self.p["SKU"].isin(d["SKU"])]).copy()
        for kolom, seri in (("terjual", jual["Jumlah"].sum()), ("omzet", jual["nilai"].sum()), ("transaksi", t.groupby("SKU").size()), ("n_jual", jual.size()), ("masuk", masuk["Jumlah"].sum())):
            p[kolom] = p["SKU"].map(seri).fillna(0)
        return p

    # ---------- bentuk jawaban ----------
    @staticmethod
    def _k(teks, sku=None, tabel=None, data=None):
        return {"jenis": "analisis", "teks": teks, "sku": sku, "data": data, "tabel": tabel}

    def _daftar(self, d, ukuran, judul, n=MAKS_DAFTAR, sebut_jumlah=True):
        """d sudah terurut."""
        if d.empty:
            return self._k(f"Tidak ada {judul}.")
        top = d.head(min(n, MAKS_DAFTAR))
        kolom = [u for u in ([ukuran] if isinstance(ukuran, str) else ukuran) if u]
        isi = lambda r: ", ".join(FORMAT[u](getattr(r, u)) for u in kolom)
        if len(top) == 1 and len(d) == 1:
            awal = f"Ada 1 {judul}:"
        else:
            awal = f"Ada {ribu(len(d))} {judul}." + (f" Berikut {len(top)} di antaranya:" if len(top) < len(d) else "") if sebut_jumlah else f"Berikut {len(top)} {judul}:"
        baris = "\n".join(f"{i}. {r.nama} ({isi(r)})" for i, r in enumerate(top.itertuples(), 1))
        tabel = d[list(dict.fromkeys(["SKU", "nama", "kategori", "harga", "stok", "terjual", "rating"] + kolom))] if len(d) > len(top) and sebut_jumlah else None
        return self._k(f"{awal}\n{baris}", top.iloc[0]["SKU"] if len(top) == 1 else None, tabel, top)

    # ---------- penjawab ----------
    def jawab(self, tanya, sku=None):
        q = re.sub(r"\s+", " ", tanya.lower().replace("_", " ")).strip(" ?.!")
        q = re.sub(r"\b(omzet|omset|pendapatan|kategori|lokasi|sku|keluhan|komentar|emosi|transaksi|restock|persentase|isi|asal)nya\b", r"\1 nya", q)
        if INFO_DATA.search(q):
            return self.info_data()
        if REKOM.search(q) or re.search(r"\b(apa itu|beda\w*|perbedaan|jelaskan|arti\w*|maksud\w*)\b.*\b(stock ?in|sale)\b", q):
            return None
        q = self._kodekan(q)
        pr = None if re.search(r"\bkapan\b", q) else self.periode(q) if WAKTU_JUAL.search(q) or re.search(r"\b(bulan|minggu|hari|tanggal)\b", q) and self.ukuran(q) else None
        for fn in (self.banding_periode, self.banding_kategori, self.banding_produk, self.per_kategori, self.selisih, self.cukup, self.harga_jumlah, self.transaksi_terbesar, self.restock_terakhir):
            k = fn(q, sku)
            if k:
                return k
        if BANDING.search(q):
            return None
        if ISI_ULASAN.search(q) and not (TURUN.search(q) or NAIK.search(q) or re.search(r"\b(berapa|brp|jumlah|total|persen\w*)\b", q) or SYARAT["neg"].search(q) or SYARAT["pos"].search(q)):
            return self.isi_ulasan(q, sku)
        k = self.emosi(q, sku) or self.persen(q, sku) or self.tentang_lokasi(q, sku)
        if k:
            return k
        if LAYANAN.search(q):
            return None
        k = self.per_waktu(q, sku, pr)
        if k:
            return k
        if pr:
            return self.dalam_periode(q, sku, pr)
        k = self.peringkat(q, sku) or self.tersaring(q, sku) or self.total(q, sku) or self.atribut(q, sku) or self.pencarian(q) or self.profil(q, sku)
        if k:
            return k
        m = TIDAK_ADA_DATA.search(q)
        if m and not len(self.toko.cari(q)):
            return self._k(f"Maaf, data {m.group(1)} tidak tersedia di dataset toko. Saya bisa membantu soal harga, stok, penjualan, omzet, lokasi penjual, rating, dan ulasan.")
        return None

    def _kodekan(self, q):
        """Ganti nama produk lengkap dengan kode SKU, supaya kata di dalam nama ("30 hari", "promo", "6 pcs") tidak salah dibaca."""
        if not hasattr(self, "_nama"):
            n = self.toko.p.assign(k=[" ".join(re.findall(r"[a-z0-9]+", x.lower())) for x in self.toko.p["nama"]]).drop_duplicates("k", keep=False)
            self._nama = sorted(((k, s) for k, s in zip(n["k"], n["SKU"]) if len(k) > 8), key=lambda x: -len(x[0]))
        polos = " ".join(re.findall(r"[a-z0-9]+", q))
        for k, sku in self._nama:
            if f" {k} " in f" {polos} ":
                return f" {polos} ".replace(f" {k} ", f" {sku.lower()} ", 1).strip()
        return q

    def banding_periode(self, q, sku):
        ms = list(re.finditer(rf"\b(?:bulan )?({'|'.join(BULAN)})(?: 20\d\d)?\b", q))
        if len(ms) < 2 or not WAKTU_JUAL.search(q) or re.search(r"\b(sampai|hingga|sd)\b", q):
            return None
        c = self.cakupan(re.sub(r"\bbulan\b", " ", BANDING.sub(" ", re.sub(rf"\b({'|'.join(BULAN)}|20\d\d)\b", " ", q))), sku)
        if c is None:
            return self._tak_ada(q)
        baris, jual = [], []
        for m in ms:
            a, b, label, _ = self.periode("bulan " + m.group(0).replace("bulan ", ""))
            p = self.hitung_periode(a, b, c[0])
            jual.append(p["terjual"].sum())
            baris.append(f"- {label}: terjual {unit(p['terjual'].sum())}, omzet {rp(p['omzet'].sum())}" if b >= self.awal_data and a <= self.akhir_data else f"- {label}: tidak ada data")
        return self._k(f"Perbandingan penjualan {c[1]}:\n" + "\n".join(baris) + (f"\nPenjualan {'naik' if jual[1] > jual[0] else 'turun' if jual[1] < jual[0] else 'tetap'} {unit(abs(jual[1] - jual[0]))} ({self._pct(abs(jual[1] - jual[0]), jual[0])})." if len(jual) == 2 and jual[0] else "") + f"\nData tersedia {tgl(self.awal_data)} sampai {tgl(self.akhir_data)}.")

    def info_data(self):
        p, t = self.p, self.t
        return self._k(f"Data toko berisi {ribu(len(p))} produk di {p['kategori'].nunique()} kategori, {ribu(len(t))} transaksi "
                       f"({ribu((t['jenis'] == 'SALE').sum())} penjualan dan {ribu((t['jenis'] == 'STOCK_IN').sum())} restock), dan {ribu(len(self.ulasan))} ulasan pelanggan. "
                       f"Transaksinya dari {tgl(self.awal_data)} sampai {tgl(self.akhir_data)}. Data stok dan transaksi bersifat sintetis.")

    def _tak_ada(self, q):
        if not KATA_TOKO.search(q) and self.ukuran(q) is None:
            return None  # bukan pertanyaan toko; biar ditolak oleh konteks.py
        return self._k("Maaf, produk atau kategori yang ditanyakan tidak ditemukan di katalog.")

    def dalam_periode(self, q, sku, pr):
        a, b, label, sisa = pr
        if b < self.awal_data or a > self.akhir_data:
            return self._k(f"Maaf, tidak ada data transaksi untuk {label}. Data yang tersedia hanya {tgl(self.awal_data)} sampai {tgl(self.akhir_data)}.")
        if a < self.awal_data or b > self.akhir_data:
            label += f" (data hanya {tgl(max(a, self.awal_data))} sampai {tgl(min(b, self.akhir_data))})" if "dalam data" not in label else ""
        u = self.ukuran(sisa)
        u = u if u in ("omzet", "transaksi", "masuk") else "terjual"
        per_kategori = re.search(r"\bkategori\b", sisa) and self.toko._kategori(sisa) is None
        rujuk = re.search(r"\bkategori\b", sisa) if per_kategori else None
        c = self.cakupan(sisa.replace("kategori", " ") if rujuk else sisa, sku)
        if c is None:
            return self._tak_ada(q)
        d, nama, macam = c
        p = self.hitung_periode(a, b, d)
        naik, turun = NAIK.search(sisa), TURUN.search(sisa)
        if per_kategori:
            return self._ranking_kategori(p, u, bool(naik), self._n(sisa, 1 if naik or turun else MAKS_DAFTAR), f" pada {label}")
        ramai = re.search(r"\b(produk|barang|item)\b.*\b(apa|mana|saja|aja)\b|\b(daftar|list)\b", sisa) and macam != "produk"
        if naik or turun or ramai or re.search(r"\blaris\b|\blaku\b", sisa) and macam != "produk":
            p = p[p[u] > 0] if not naik else p
            p = p.sort_values([u, "nama"], ascending=[bool(naik), True])
            return self._urutan(p, u, bool(naik), self._n(sisa, 1 if (naik or turun) else MAKS_DAFTAR), nama, f" pada {label}", sisa)
        isi = {"terjual": f"{unit(p['terjual'].sum())} terjual dari {ribu(p['n_jual'].sum())} transaksi, dengan omzet {rp(p['omzet'].sum())}",
               "omzet": f"omzet {rp(p['omzet'].sum())} dari {unit(p['terjual'].sum())} yang terjual",
               "transaksi": f"{ribu(p['transaksi'].sum())} transaksi", "masuk": f"{unit(p['masuk'].sum())} stok masuk (restock)"}[u]
        return self._k(f"Pada {label}, {nama} mencatat {isi}.", d.iloc[0]["SKU"] if macam == "produk" else None)

    def _n(self, q, bawaan):
        n = self.toko._minta(q)
        m = re.search(rf"\b{_N} (?:kategori|kota|lokasi|bulan|hari)\b|\b(?:top|daftar) {_N}\b", q)
        return n or (_angka(m.group(1) or m.group(2)) if m else bawaan)

    def _urutan(self, d, u, naik, n, nama, akhiran, q):
        """Peringkat produk, termasuk 'termahal kedua'."""
        sifat = f"{JUDUL[u]} {'terendah' if naik else 'tertinggi'}"
        di = "" if nama == "seluruh toko" else f" untuk {nama}"
        if d.empty:
            return self._k(f"Tidak ada data {JUDUL[u]}{di}{akhiran}.")
        m = re.search(r"\b(" + "|".join(URUTAN) + r")\b|\b(?:urutan |nomor |peringkat |ranking )?ke-?\s?(\d{1,2})\b|\b(?:urutan|nomor|peringkat|ranking) (\d{1,2})\b", q)
        lain = [x for x in ("harga", "stok", "terjual", "rating") if x != u and re.search(rf"\b{x}(nya)?\b", q)]
        if m:
            i = URUTAN.get(m.group(1)) or int(m.group(2) or m.group(3))
            if not 1 <= i <= len(d):
                return self._k(f"Hanya ada {len(d)} produk{di}.")
            r = d.iloc[i - 1]
            return self._k(f"Produk dengan {sifat} urutan ke-{i}{di}{akhiran} adalah {r['nama']} ({', '.join(FORMAT[x](r[x]) for x in [u] + lain)}).", r["SKU"])
        if n == 1:
            r = d.iloc[0]
            seri = int((d[u] == r[u]).sum())
            catatan = f" Ada {ribu(seri)} produk dengan nilai yang sama." if seri > 1 else ""
            return self._k(f"Produk dengan {sifat}{di}{akhiran} adalah {r['nama']} ({', '.join(FORMAT[x](r[x]) for x in [u] + lain)}).{catatan}", r["SKU"],
                           d.loc[d[u] == r[u], ["SKU", "nama", "kategori", "harga", "stok", u]].loc[:, lambda x: ~x.columns.duplicated()] if seri > 1 else None)
        return self._daftar(d.head(min(n, MAKS_DAFTAR)), [u] + lain, f"produk dengan {sifat}{di}{akhiran}", n, sebut_jumlah=False)

    def _ranking_kategori(self, p, u, naik, n, akhiran=""):
        g = p.groupby("kategori").agg(**{u: (u, "mean" if u in ("rating", "harga") else "sum")}).reset_index().sort_values([u, "kategori"], ascending=[naik, True])
        sifat = f"{'rata-rata ' if u in ('rating', 'harga') else ''}{JUDUL[u]} {'terendah' if naik else 'tertinggi'}{akhiran}"
        if n == 1:
            return self._k(f"Kategori dengan {sifat} adalah {g.iloc[0]['kategori']} ({FORMAT[u](g.iloc[0][u])}).")
        top = g.head(min(n, MAKS_DAFTAR))
        return self._k(f"Berikut {len(top)} kategori dengan {sifat}:\n" + "\n".join(f"{i}. {r.kategori} ({FORMAT[u](getattr(r, u))})" for i, r in enumerate(top.itertuples(), 1)),
                       tabel=g if len(g) > len(top) else None)

    def per_waktu(self, q, sku, pr):
        """Tren per bulan/minggu/hari dan 'bulan apa penjualan tertinggi'."""
        m = re.search(r"\b(?:per|tiap|setiap|semua) ?(bulan|minggu|hari)\b|\b(bulan|minggu|hari|tanggal) (?:apa|mana|berapa|dengan|yang|paling|ter(?!akhir))|\b(bulan|minggu|hari)an\b", pr[3] if pr else q)
        tren = re.search(r"\b(tren|trend|perkembangan|grafik|performa|kinerja)\b", q)
        if not (m or tren) or not (WAKTU_JUAL.search(q) or self.ukuran(q) in ("omzet", "masuk")):
            return None
        satuan = next((g for g in m.groups() if g), "bulan") if m else "bulan"
        satuan = "hari" if satuan == "tanggal" else satuan
        sisa = pr[3] if pr else q
        c = self.cakupan(re.sub(r"\b(bulan|minggu|hari|tanggal)(an)?\b", " ", sisa), sku)
        if c is None:
            return self._tak_ada(q)
        d, nama, macam = c
        t = self.t[self.t["SKU"].isin(d["SKU"])]
        if pr:
            t = t[(t["tanggal"] >= pr[0]) & (t["tanggal"] <= pr[1])]
        u = self.ukuran(q)
        u = u if u in ("omzet", "masuk", "transaksi") else "terjual"
        t = t[t["jenis"] == "STOCK_IN"] if u == "masuk" else t[t["jenis"] == "SALE"] if u != "transaksi" else t
        if t.empty:
            return self._k(f"Tidak ada data {JUDUL[u]} untuk {nama} pada periode itu.")
        kunci = {"bulan": lambda x: x.replace(day=1), "minggu": lambda x: x - timedelta(x.weekday()), "hari": lambda x: x}[satuan]
        g = t.groupby(t["tanggal"].map(kunci)).agg(terjual=("Jumlah", "sum"), masuk=("Jumlah", "sum"), omzet=("nilai", "sum"), transaksi=("SKU", "size"))
        tulis = {"bulan": lambda x: f"{NAMA_BULAN[x.month]} {x.year}", "minggu": lambda x: f"minggu mulai {tgl(x)}", "hari": tgl}[satuan]
        sebagian = (f" Catatan: data dimulai {tgl(self.awal_data)} dan berakhir {tgl(self.akhir_data)}, jadi September dan Desember tidak penuh sebulan."
                    if satuan == "bulan" and not pr else "")
        sku1 = d.iloc[0]["SKU"] if macam == "produk" else None
        if NAIK.search(q) or TURUN.search(q):
            x = g[u].idxmin() if NAIK.search(q) else g[u].idxmax()
            return self._k(f"{JUDUL[u].capitalize()} {'terendah' if NAIK.search(q) else 'tertinggi'} untuk {nama} terjadi pada {tulis(x)} ({FORMAT[u](g[u][x])}).{sebagian}", sku1)
        if re.search(r"\brata\b", q):
            hari = ((pr[1] if pr else self.akhir_data) - (pr[0] if pr else self.awal_data)).days + 1
            bagi = {"hari": hari, "minggu": hari / 7, "bulan": hari / 30}[satuan]
            return self._k(f"Rata-rata {JUDUL[u]} per {satuan} untuk {nama} adalah {FORMAT[u](g[u].sum() / bagi).replace('terjual ', '')}, dihitung dari {hari} hari data.", sku1)
        baris = [f"- {tulis(x)}: {FORMAT[u](g[u][x])}" + (f", omzet {rp(g['omzet'][x])}" if u == "terjual" else "") for x in g.index]
        tabel = g[[u] + (["omzet"] if u == "terjual" else [])].reset_index() if len(baris) > 15 else None
        return self._k(f"{JUDUL[u].capitalize()} per {satuan} untuk {nama}:\n" + "\n".join(baris[-15:]) + (f"\n{sebagian.strip()}" if sebagian else ""), sku1, tabel)

    def peringkat(self, q, sku):
        naik, turun = NAIK.search(q), TURUN.search(q)
        if not (naik or turun):
            return None
        posisi = re.search(r"\b(" + "|".join(URUTAN) + r")\b|\b(?:urutan |nomor |peringkat )?ke-\s?\d", q)
        d0, label, sisa = self.saring(q, self.p)
        u = self.ukuran(re.sub(r"\bstok\w* (?:habis|aman)\b", " ", sisa)) or "terjual"
        baru = u in ("omzet", "masuk", "neg", "pos", "n_ulasan", "transaksi", "awal", "nilai_stok") or naik and u in ("rating", "terjual") or posisi or (
            label and not (len(label) == 1 and (label[0].startswith("dengan harga") or label[0] == "berstatus Low Stock"))) or re.search(r"\b(terpopuler|populer|terfavorit|disukai|diminati|terbesar)\b", q)
        kat_apa = re.search(r"\bkategori (?:apa|mana)\b", sisa)
        if not baru and not kat_apa:
            return None
        if re.search(r"\bkategori\b", sisa) and self.toko._kategori(sisa) is None:
            if self.ukuran(re.sub(r"\bter\w+|\bpaling \w+", " ", sisa)) is None and re.search(r"\b(produk|barang)(nya)?\b", sisa) and not re.search(r"laku|laris|murah|mahal", sisa):
                u = "n"
            return self._ranking_kategori(d0.assign(n=1), u, bool(naik), self._n(sisa, 1))
        c = self.cakupan(sisa, None)
        if c is None:
            return self._tak_ada(q)
        if c[2] == "produk":
            return None  # kata "termurah" bagian dari nama produknya
        d = d0[d0["SKU"].isin(c[0]["SKU"])]
        kedua = ["omzet" if u == "terjual" else "terjual", "nama"]
        d = d.sort_values([u] + kedua, ascending=[bool(naik), False, True])
        return self._urutan(d, u, bool(naik), self._n(sisa, 1), c[1], "".join(" " + x for x in label), sisa)

    def tersaring(self, q, sku):
        """Daftar atau jumlah produk dengan filter: rating, terjual, stok, status, lokasi, harga."""
        d0, label, sisa = self.saring(q, self.p)
        hitung = HITUNG.search(q)
        hanya_harga = len(label) == 1 and label[0].startswith("dengan harga")
        if not label or hanya_harga and not hitung:
            return None
        c = self.cakupan(HITUNG.sub(" ", sisa), None)
        if c is None:
            return None if hanya_harga else self._tak_ada(q)
        d, nama, macam = c
        if label[0].startswith("berstatus") and len(label) == 1 and (hitung or label[0] == "berstatus Low Stock" or macam == "produk"):
            if macam in ("toko", "kategori", "produk") or not hitung:
                return None  # sudah dikuasai model
        if label == ["yang stoknya habis"] and macam == "produk":
            return None
        d = d0[d0["SKU"].isin(d["SKU"])]
        u = "omzet" if any("omzet" in x for x in label) else "rating" if any("rating" in x for x in label) else "terjual" if any("penjualan" in x for x in label) else "stok" if any("stok" in x or "status" in x for x in label) else "harga"
        u = "neg" if any("negatif" in x for x in label) else "pos" if any("positif" in x for x in label) else u
        bawah = re.search(r"di ?bawah|kurang|maksimal|menipis|monitoring|harga", " ".join(label))
        d = d.sort_values([u, "terjual", "nama"], ascending=[bool(bawah), False, True])
        sebut = "" if macam == "toko" else f" {nama}" if macam == "kategori" else f" {nama.split(' (')[0]}"
        kolom = list(dict.fromkeys([u, "harga"]))
        return self._daftar(d, kolom, f"produk{sebut} {' '.join(label)}", self._n(sisa, 5 if hitung else MAKS_DAFTAR))

    def total(self, q, sku):
        """Jumlah, rata-rata, dan total untuk cakupan apa pun."""
        u = self.ukuran(q)
        rata, tot = re.search(r"\brata\b|\brata-rata\b|\brerata\b", q), re.search(r"\b(total|jumlah|seluruh|semua|berapa|brp)\b", q)
        hitung = HITUNG.search(q) and u is None
        banyak = self.beberapa(q, sku)
        if banyak:
            return banyak
        if not (hitung or u and (rata or tot) or u in ("omzet", "nilai_stok", "masuk", "transaksi")):
            return None
        c = self.cakupan(HITUNG.sub(" ", q) if hitung else q, sku)
        if c is None:
            return None
        d, nama, macam = c
        p = self.p[self.p["SKU"].isin(d["SKU"])]
        khusus = u in ("omzet", "transaksi", "masuk", "nilai_stok")
        if macam == "jenis" and u in ("stok", "terjual") and not re.search(r"\b(total|semua|seluruh|keseluruhan|jumlah stok)\b", q) and not rata:
            return None  # "stok X sisa berapa" dengan beberapa varian: model menulis rinciannya
        if macam == "produk" and not (u in ("omzet", "transaksi", "nilai_stok", "masuk", "awal")):
            return None
        if macam in ("toko", "kategori") and not (khusus or rata and u not in ("harga", "rating") or u in ("n_ulasan",)):
            return None
        sku1 = p.iloc[0]["SKU"] if macam == "produk" else None
        if hitung:
            k = self.toko._daftar_produk(q, d, "")
            return self._k(f"Ada {ribu(len(p))} produk yang cocok dengan {nama.split(' (')[0]}, dengan total stok {unit(p['stok'].sum())}. Contohnya:\n"
                           + "\n".join(f"{i}. {r.nama} ({rp(r.harga)}, stok {unit(r.stok)})" for i, r in enumerate(k["data"].head(5).itertuples(), 1)),
                           tabel=k["semua"][["SKU", "nama", "kategori", "harga", "stok", "terjual", "rating"]] if len(p) > 5 else None, data=k["data"].head(5))
        if u == "masuk" and re.search(r"\b(apa|mana) (?:saja |aja )?(?:yang )?", q) and macam != "produk":
            return self._daftar(p[p["masuk"] > 0].sort_values(["masuk", "nama"], ascending=[False, True]), "masuk", "produk yang pernah direstock")
        if u == "harga" and macam == "jenis" and re.search(r"\btotal harga\b", q):
            return self._k(f"Total harga {nama}, masing-masing 1 unit, adalah {rp(p['harga'].sum())}.")
        if rata or u in ("harga", "rating"):
            if not rata:
                return None
            return self._k(f"Rata-rata {JUDUL[u]} {'' if macam == 'produk' else 'produk '}{nama} adalah {FORMAT[u](p[u].mean()).replace('terjual ', '').replace('rating ', '').replace('stok ', '')}.", sku1)
        x = p[u].sum()
        tambahan = {"omzet": f" dari {unit(p['terjual'].sum())} yang terjual", "n_ulasan": f" ({ribu(p['pos'].sum())} positif dan {ribu(p['neg'].sum())} negatif)",
                    "nilai_stok": f" ({unit(p['stok'].sum())} dikali harga masing-masing)"}.get(u, "")
        nilai = FORMAT[u](x).replace("terjual ", "").replace("stok awal ", "").replace("stok masuk ", "").replace("stok ", "")
        awal = JUDUL[u].capitalize() if macam == "produk" else f"Total {JUDUL[u]}"
        return self._k(f"{awal} {nama} adalah {nilai}{tambahan}.", sku1)

    def beberapa(self, q, sku):
        """Dua ukuran atau lebih untuk cakupan yang sama: 'berapa stok dan penjualan kategori books'."""
        if REKOM.search(q) or re.search(r"\bstok (?:awal|masuk)\b|\b(?:dua|tiga) varian\b", q):
            return None
        us = [u for u, pola in (("harga", r"harga\w*"), ("stok", r"stok\w*"), ("terjual", r"terjual|penjualan\w*"), ("omzet", r"omzet|omset|pendapatan"),
                                ("rating", r"rating\w*"), ("n_ulasan", r"ulasan\w*|review\w*")) if re.search(rf"\b(?:{pola})\b", q)]
        if len(us) < 2 or us == ["harga", "stok"]:
            return None
        c = self.cakupan(q, sku)
        if c is None or c[2] == "jenis" and len(c[0]) > 5:
            return None
        p = self.p[self.p["SKU"].isin(c[0]["SKU"])]
        if c[2] in ("toko", "kategori"):
            if us == ["harga", "stok"]:
                return None
            nilai = {"harga": lambda: f"harga rata-rata {rp(p['harga'].mean())}", "rating": lambda: f"rating rata-rata {des(p['rating'].mean())}"}
            return self._k(f"{c[1][0].upper() + c[1][1:]}: " + ", ".join(nilai[u]() if u in nilai else FORMAT[u](p[u].sum()) if u not in ("omzet",) else f"omzet {rp(p[u].sum())}" for u in us) + ".")
        if c[2] == "produk" and set(us) & {"harga", "n_ulasan", "rating", "stok"} & set(kata(c[1])):
            return None  # kata "harga" bagian dari nama produknya
        tulis = lambda r: f"{r.nama}: " + ", ".join(("harga " if u == "harga" else "omzet " if u == "omzet" else "") + FORMAT[u](getattr(r, u)) for u in us) + "."
        baris = [tulis(r) for r in p.itertuples()]
        return self._k(baris[0] if len(baris) == 1 else "\n".join(f"{i}. {b}" for i, b in enumerate(baris, 1)), p.iloc[0]["SKU"] if len(p) == 1 else None, data=p)

    def profil(self, q, sku):
        """'info SSD Midasforce' atau hanya nama produknya: semua data penting."""
        if self.ukuran(q) or not (re.search(r"\b(info\w*|detail\w*|spesifikasi|jelaskan|ceritakan|profil|deskripsi)\b", q) or not re.search(
                r"\b(apa|apakah|kenapa|mengapa|siapa|bagaimana|gimana|kapan|ada|masih|tersedia|beli|sentimen|status|emosi|riwayat|histori|bisa|cara|resep|obat)\b", q)):
            return None
        c = self.cakupan(re.sub(r"\b(jelaskan|ceritakan|profil|deskripsi|tentang|produk)\b", " ", q), sku)
        if c is None or c[2] != "produk":
            return None
        r = self.p[self.p["SKU"] == c[0].iloc[0]["SKU"]].iloc[0]
        lok = ", ".join(self.ulasan.loc[self.ulasan["SKU"] == r["SKU"], "lokasi"].dropna().unique()[:3])
        return self._k(f"{r['nama']} ({r['SKU']}):\n- Kategori: {r['kategori']}\n- Harga: {rp(r['harga'])}\n- Stok: {unit(r['stok'])} ({r['status']})\n"
                       f"- Terjual: {unit(r['terjual'])}, omzet {rp(r['omzet'])}\n- Rating: {des(r['rating'])} dari 5\n"
                       f"- Ulasan: {r['pos']} positif, {r['neg']} negatif\n- Lokasi penjual: {lok}", r["SKU"])

    def cukup(self, q, sku):
        m = re.search(rf"\bcukup\b.*?\b(\d[\d.]*)\b", q)
        if not m:
            return None
        c = self.cakupan(q[:m.start(1)] + " " + re.sub(r"^\s*(unit|pcs|buah|orang)\b", " ", q[m.end(1):]), sku)
        if c is None or c[2] != "produk":
            return None
        n, r = int(m.group(1).replace(".", "")), c[0].iloc[0]
        return self._k(f"{'Cukup' if r['stok'] >= n else 'Tidak cukup'}. Stok {r['nama']} saat ini {unit(r['stok'])}, sedangkan yang dibutuhkan {unit(n)}.", r["SKU"])

    def transaksi_terbesar(self, q, sku):
        if not re.search(r"\btransaksi (?:\w+ )?(?:terbesar|tertinggi|termahal|paling (?:besar|tinggi|mahal))", q) or re.search(r"\b(produk|kategori|bulan|hari) (?:apa|mana|dengan)\b|\bjumlah\b", q):
            return None
        pr = self.periode(q)
        t = self.t[self.t["jenis"] == "SALE"]
        t = t[(t["tanggal"] >= pr[0]) & (t["tanggal"] <= pr[1])] if pr else t
        if t.empty:
            return None
        r = t.loc[t["nilai"].idxmax()]
        p = self.p[self.p["SKU"] == r["SKU"]].iloc[0]
        return self._k(f"Transaksi penjualan dengan nilai terbesar{' pada ' + pr[2] if pr else ''} adalah {p['nama']}, {unit(r['Jumlah'])} senilai {rp(r['nilai'])}, pada {tgl(r['tanggal'])}.", p["SKU"])

    def restock_terakhir(self, q, sku):
        """Restock terakhir seluruh toko atau kategori; untuk satu produk dijawab atribut()."""
        if not re.search(r"\brestock\b|\bbarang masuk\b", q) or not re.search(r"\b(kapan|terakhir)\b", q) or re.search(r"\bhari terakhir|minggu terakhir|bulan terakhir", q):
            return None
        c = self.cakupan(q, sku)
        if c is None or c[2] == "produk":
            return None
        t = self.t[(self.t["jenis"] == "STOCK_IN") & self.t["SKU"].isin(c[0]["SKU"])]
        if t.empty:
            return self._k(f"Belum ada restock untuk {c[1]} dalam periode data.")
        akhir = t[t["tanggal"] == t["tanggal"].max()]
        nama = self.p.set_index("SKU")["nama"]
        return self._k(f"Restock terakhir untuk {c[1]} terjadi pada {tgl(akhir['tanggal'].iloc[0])}:\n" + "\n".join(
            f"{i}. {nama[r.SKU]} ({unit(r.Jumlah)})" for i, r in enumerate(akhir.head(MAKS_DAFTAR).itertuples(), 1)))

    def atribut(self, q, sku):
        """Kolom produk yang belum dilatih ke model: SKU, kategori, stok awal/masuk, omzet, terakhir restock."""
        minta = [n for n, pola in (("kategori", r"\bkategori(?:nya)?\b"), ("SKU", r"\b(?:sku|kode produk|id produk)(?:nya)?\b"), ("awal", r"\bstok awal\w*\b"),
                                   ("masuk", r"\b(?:stok masuk|barang masuk|restock|direstock)\b"), ("omzet", r"\b(?:omzet|omset|pendapatan)\w*\b")) if re.search(pola, re.sub(r"\bsku\s?\d{5}\b", " ", q))]
        if RIWAYAT.search(q) and not re.search(r"restock|omzet|omset", q):
            return None
        if not minta or self.toko._kategori(q):
            return None
        if minta == ["SKU"] and re.search(r"\bsku\s?\d{5}\b", q) and self.ukuran(q):
            return None
        if "masuk" in minta and re.search(r"\b(produk|barang) (?:apa|mana)", q):
            return self._daftar(self.p[self.p["masuk"] > 0].sort_values(["masuk", "nama"], ascending=[False, True]), "masuk", "produk yang pernah direstock")
        c = self.cakupan(re.sub(r"\bkategori(nya)?\b", " ", q), sku)
        if c is None or c[2] not in ("produk", "jenis") :
            return None
        baris = []
        for r in self.p[self.p["SKU"].isin(c[0]["SKU"])].head(5).itertuples():
            bagian = []
            for m in minta:
                if m == "masuk":
                    t = self.t[(self.t["SKU"] == r.SKU) & (self.t["jenis"] == "STOCK_IN")]
                    bagian.append(f"stok masuk {unit(r.masuk)}, terakhir {tgl(t['tanggal'].max())}" if len(t) else "belum pernah direstock dalam periode data")
                else:
                    bagian.append({"kategori": f"kategori {r.kategori}", "SKU": f"kode {r.SKU}", "awal": f"stok awal {unit(r.awal)}", "omzet": f"omzet {rp(r.omzet)}"}[m])
            baris.append(f"{r.nama}: {', '.join(bagian)}.")
        return self._k("\n".join(f"- {b}" for b in baris) if len(baris) > 1 else baris[0], c[0].iloc[0]["SKU"] if len(c[0]) == 1 else None)

    def pencarian(self, q):
        """'ada yang jual sepatu?' -> daftar, bukan data tiga produk acak."""
        if not re.search(r"^(?:apakah |apa )?(?:ada|jual|menjual|punya|cari|carikan|toko ini (?:jual|punya))\b|\b(?:ada|tersedia)$", q) or self.ukuran(q):
            return None
        c = self.cakupan(q, None)
        if c is None or c[2] != "jenis" or len(c[0]) <= 3:
            return None
        return self._daftar(self.p[self.p["SKU"].isin(c[0]["SKU"])].sort_values(["terjual", "nama"], ascending=[False, True]), ["harga", "stok"],
                            f"produk {c[1].split(' (')[0]}", 5)

    def isi_ulasan(self, q, sku):
        c = self.cakupan(q, sku)
        if c is None:
            return self._tak_ada(q)
        u = self.ulasan[self.ulasan["SKU"].isin(c[0]["SKU"])].copy()
        mau = "Negative" if re.search(r"negatif|keluhan|dikeluhkan|jelek|buruk|kecewa", q) else "Positive" if re.search(r"positif|bagus|baik|puas", q) else None
        kata_mau = {"Negative": " negatif", "Positive": " positif", None: ""}[mau]
        pilih = u[u["sentimen"] == mau] if mau else u
        sku1 = c[0].iloc[0]["SKU"] if c[2] == "produk" else None
        if pilih.empty:
            return self._k(f"Tidak ada ulasan{kata_mau} untuk {c[1]}.", sku1)
        pilih = pilih.assign(rapi=pilih["teks"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()).drop_duplicates("rapi")
        pilih = pilih.assign(jarak=(pilih["rapi"].str.len() - 120).abs()).sort_values("jarak", kind="stable").head(self._n_ulasan(q))
        potong = lambda s: s if len(s) <= 250 else s[:250].rsplit(" ", 1)[0] + "..."
        baris = "\n".join(f"{i}. \"{potong(r.rapi)}\" (bintang {r.bintang}, {NAMA_EMOSI[r.emosi]})" for i, r in enumerate(pilih.itertuples(), 1))
        return self._k(f"{c[1]} punya {ribu((u['sentimen'] == 'Positive').sum())} ulasan positif dan {ribu((u['sentimen'] == 'Negative').sum())} ulasan negatif. Contoh ulasan{kata_mau}:\n{baris}", sku1)

    @staticmethod
    def _n_ulasan(q):
        m = re.search(rf"\b{_N} (?:contoh |buah )?(?:ulasan|review|komentar|keluhan|testimoni)", q)
        return min(_angka(m.group(1)), MAKS_DAFTAR) if m else 3

    def emosi(self, q, sku):
        cocok = [e for e, pola in EMOSI.items() if re.search(rf"\b(?:{pola})\b", q)]
        if not re.search(r"\bemosi\w*\b", q) and not (cocok and re.search(r"\b(pelanggan\w*|pembeli\w*|ulasan|review)\b", q)):
            return None
        if cocok and re.search(r"\bkategori\b", q) and self.toko._kategori(q) is None or cocok and re.search(r"\bproduk (?:apa|yang|dengan)\b", q) and TURUN.search(q):
            u = self.ulasan[self.ulasan["emosi"].isin(cocok)].merge(self.p[["SKU", "nama", "kategori"]], on="SKU")
            n = u.groupby("kategori" if "kategori" in q else "nama").size().sort_values(ascending=False).head(self._n(q, 5))
            return self._k(f"Ulasan dengan emosi {' / '.join(NAMA_EMOSI[e] for e in cocok)} terbanyak ada di:\n" + "\n".join(f"{i}. {k} ({ribu(x)} ulasan)" for i, (k, x) in enumerate(n.items(), 1)))
        sisa = re.sub(r"\b(emosi\w*|dominan|marah|takut|cemas|khawatir|senang|bahagia|gembira|cinta|love|sedih|kecewa|anger|fear|happy|sadness)\b", " ", q)
        c = self.cakupan(sisa, sku)
        if c is None or c[2] == "produk" and not cocok:
            return None  # emosi dominan satu produk sudah dikuasai model
        u = self.ulasan[self.ulasan["SKU"].isin(c[0]["SKU"])]
        n = u["emosi"].value_counts()
        if cocok:
            return self._k("; ".join(f"Ada {ribu(n.get(e, 0))} ulasan dengan emosi {NAMA_EMOSI[e]} untuk {c[1]} ({self._pct(n.get(e, 0), len(u))})" for e in cocok)
                           + f", dari {ribu(len(u))} ulasan.")
        return self._k(f"Emosi yang paling banyak di ulasan {c[1]} adalah {NAMA_EMOSI[n.index[0]]}. Rinciannya dari {ribu(len(u))} ulasan:\n"
                       + "\n".join(f"- {NAMA_EMOSI[e]}: {ribu(x)} ({self._pct(x, len(u))})" for e, x in n.items()))

    @staticmethod
    def _pct(x, total):
        return f"{100 * x / total:.1f}%".replace(".", ",") if total else "0%"

    def persen(self, q, sku):
        if not re.search(r"\b(persen\w*|persentase\w*|proporsi|kontribusi|porsi)\b", q):
            return None
        c = self.cakupan(q, sku)
        if c is None:
            return self._tak_ada(q)
        p, sku1 = self.p[self.p["SKU"].isin(c[0]["SKU"])], c[0].iloc[0]["SKU"] if c[2] == "produk" else None
        u = self.ukuran(q)
        if u in ("pos", "neg", "n_ulasan") or re.search(r"\bsentimen", q):
            a, b = p["pos"].sum(), p["neg"].sum()
            return self._k(f"Dari {ribu(a + b)} ulasan {c[1]}, {self._pct(a, a + b)} positif ({ribu(a)}) dan {self._pct(b, a + b)} negatif ({ribu(b)}).", sku1)
        for nama, pola, syarat in STATUS:
            if pola.search(q):
                n = int(syarat(p).sum())
                return self._k(f"{self._pct(n, len(p))} produk {c[1]} {nama} ({ribu(n)} dari {ribu(len(p))} produk).")
        u = u if u in ("omzet", "stok", "terjual", "transaksi", "nilai_stok") else "terjual"
        return self._k(f"{c[1][0].upper() + c[1][1:]} menyumbang {self._pct(p[u].sum(), self.p[u].sum())} dari {JUDUL[u]} seluruh toko ({FORMAT[u](p[u].sum())}).", sku1)

    def tentang_lokasi(self, q, sku):
        if re.search(r"\bibu ?kota\b", q) or not re.search(r"\b(lokasi\w*|kota|daerah|asal\w*|dikirim dari|dari mana)\b", q):
            return None
        if self.saring(q, self.p)[1]:
            return None
        c = self.cakupan(re.sub(r"\b(daerah|dari|mana)\b", " ", q), sku)
        if c is None:
            return self._tak_ada(q)
        if c[2] == "toko" and sku is not None and re.search(r"\bmana\b", q) and not re.search(r"\b(ter\w+|paling|toko|penjual\w*)\b", q):
            d = self.toko.p[self.toko.p["SKU"] == sku]
            c = (d, d.iloc[0]["nama"], "produk")
        u = self.ulasan[self.ulasan["SKU"].isin(c[0]["SKU"])].drop_duplicates(["SKU", "lokasi"])
        n = u["lokasi"].value_counts()
        if c[2] == "produk":
            return self._k(f"{c[1]} dijual dari {', '.join(n.index)}.", c[0].iloc[0]["SKU"])
        jml = self._n(q, 5)
        baris = "\n".join(f"{i}. {l} ({ribu(x)} produk)" for i, (l, x) in enumerate(n.head(jml).items(), 1))
        return self._k(f"Lokasi penjual terbanyak untuk {c[1]} adalah {n.index[0]} ({ribu(n.iloc[0])} produk). Urutan teratas dari {len(n)} lokasi:\n{baris}",
                       tabel=n.rename("produk").reset_index() if len(n) > jml else None)

    def banding_kategori(self, q, sku):
        if not BANDING.search(q) and not re.search(r"\bkategori\b.*\b(dan|atau)\b", q):
            return None
        bersih = BUANG.sub(" ", re.sub(r"\b(kategori|produk|barang|antara)\b", " ", BANDING.sub(lambda m: " vs " if m.group(0) in ("vs", "versus") else " ", q)))
        nama = []
        for b in re.split(r"\s+(?:dan|atau|dengan|sama|vs|versus)\s+|,", bersih):
            frasa = " ".join(w for w in kata(b) if w not in STOP or w in ("and",))
            kat = next((k for k in self.toko.kategori.values() if kata(k) == kata(frasa)), None) or ALIAS_POLOS.get(frasa)
            if kat and kat not in nama:
                nama.append(kat)
        if len(nama) < 2 or self.periode(q):
            return None
        g = self.p[self.p["kategori"].isin(nama)].groupby("kategori").agg(n=("SKU", "size"), stok=("stok", "sum"), terjual=("terjual", "sum"), omzet=("omzet", "sum"),
                                                                       harga=("harga", "mean"), rating=("rating", "mean")).loc[nama]
        baris = "\n".join(f"{i}. {r.Index}: {ribu(r.n)} produk, stok {unit(r.stok)}, terjual {unit(r.terjual)}, omzet {rp(r.omzet)}, harga rata-rata {rp(r.harga)}, rating {des(r.rating)}"
                          for i, r in enumerate(g.itertuples(), 1))
        return self._k(f"Berikut perbandingan kategorinya:\n{baris}\nPenjualan tertinggi: {g['terjual'].idxmax()}. Omzet tertinggi: {g['omzet'].idxmax()}. Harga rata-rata termurah: {g['harga'].idxmin()}."
                       + ("" if BANDING.search(q) else f"\nGabungan: {ribu(g['n'].sum())} produk, stok {unit(g['stok'].sum())}, terjual {unit(g['terjual'].sum())}, omzet {rp(g['omzet'].sum())}."))

    def banding_produk(self, q, sku):
        """'lebih laris mana A atau B': kesimpulan selain harga termurah, yang tidak dilatih ke model."""
        pilih = next(((u, naik) for pola, u, naik in ((r"laris|laku|terjual|penjualan|populer", "terjual", False), (r"rating|bagus|baik", "rating", False), (r"stok", "stok", False),
                                                     (r"omzet", "omzet", False), (r"mahal", "harga", False)) if re.search(rf"\b(?:{pola})\w*\b", q)), None)
        if not BANDING.search(q) or not pilih:
            return None
        k = self.toko._banding(re.sub(r"\b(apakah|laris|laku|terjual|penjualan|populer|rating|bagus|baik|stok|omzet|mahal)(nya)?\b", " ", q if re.search(r"\bbanding\w*|\bvs\b", q) else "bandingkan " + q))
        if not k or k["jenis"] != "banding":
            return None
        u, d = pilih[0], self.p.set_index("SKU").loc[list(k["data"]["SKU"])].reset_index()
        if set(kata(" ".join(d["nama"]))) & {"stok", "rating", "bagus"}:
            return None
        nilai = lambda r: (f"harga {rp(r[u])}" if u == "harga" else f"omzet {rp(r[u])}" if u == "omzet" else FORMAT[u](r[u]))
        atas = d[d[u] == d[u].max()]
        akhir = f"{JUDUL[u].capitalize()} tertinggi: {atas.iloc[0]['nama']}." if len(atas) == 1 else f"{JUDUL[u].capitalize()} tertingginya sama."
        return self._k("Berikut perbandingannya:\n" + "\n".join(f"{i}. {r['nama']}: {nilai(r)}" for i, (_, r) in enumerate(d.iterrows(), 1)) + f"\n{akhir}", data=d)

    def per_kategori(self, q, sku):
        if not re.search(r"\b(?:tiap|setiap|per|masing ?-?masing) ?(?:masing )?kategori\b", q) or self.periode(q):
            return None
        u = self.ukuran(q) or "n"
        p = self.p.assign(n=1)
        g = p.groupby("kategori")[u].agg("mean" if u in ("harga", "rating") else "sum").sort_values(ascending=False)
        return self._k(f"{'Rata-rata ' if u in ('harga', 'rating') else ''}{JUDUL[u]} per kategori, {MAKS_DAFTAR} teratas dari {len(g)}:\n".capitalize()
                       + "\n".join(f"{i}. {k} ({FORMAT[u](x)})" for i, (k, x) in enumerate(g.head(MAKS_DAFTAR).items(), 1)), tabel=g.rename(JUDUL[u]).reset_index())

    def selisih(self, q, sku):
        if not re.search(r"\bselisih\b|\bbeda(?:nya)? (?:harga|stok|rating)|\bperbedaan (?:harga|stok|rating)", q):
            return None
        u = self.ukuran(q) or "harga"
        k = self.toko._banding("bandingkan " + re.sub(r"\b(selisih|beda(?:nya)?|perbedaan|berapa|antara)\b", " ", q))
        if not k or k["jenis"] != "banding":
            return None
        d = self.p.set_index("SKU").loc[list(k["data"]["SKU"])]
        a = d.iloc[0]
        nilai = lambda x: des(x) if u == "rating" else (rp(x) if u in ("harga", "omzet") else unit(x))
        return self._k("\n".join(f"Selisih {JUDUL[u]} {a['nama']} ({nilai(a[u])}) dan {b['nama']} ({nilai(b[u])}) adalah {nilai(abs(a[u] - b[u]))}." for _, b in d.iloc[1:].iterrows()))

    def harga_jumlah(self, q, sku):
        """'berapa harga 3 unit SSD Midasforce?', 'kalau beli 5 totalnya berapa?'"""
        m = re.search(rf"\b{_N} (?:unit|pcs|buah|biji)\b", q) or re.search(rf"\b(?:beli|pesan|ambil) {_N}\b(?! (?:gratis|gb|tb|ml|kg|gr|cm))", q)
        if not m or not re.search(r"\b(harga\w*|total\w*|bayar|beli|biaya)\b", q) or re.search(_OP + r"\s*$", q[:m.start()]):
            return None
        c = self.cakupan(re.sub(r"\b(bayar|biaya|beli|pesan|ambil|totalnya|jadi|unit|pcs|buah|biji|kalau)\b", " ", q[:m.start()] + " " + q[m.start():].replace(m.group(1), " ", 1)), sku)
        if c is None or c[2] == "produk" and c[0].empty:
            return None
        if c[2] in ("toko", "kategori"):
            return None
        n, r = _angka(m.group(1)), c[0].iloc[0]
        if c[2] == "jenis":
            return self._k(f"Ada {len(c[0])} produk yang cocok. Untuk {n} unit:\n" + "\n".join(f"{i}. {x.nama}: {rp(x.harga * n)}" for i, x in enumerate(c[0].head(5).itertuples(), 1)))
        kurang = f" Namun stoknya hanya {unit(r['stok'])}." if r["stok"] < n else ""
        return self._k(f"Harga {n} unit {r['nama']} adalah {rp(r['harga'] * n)} ({rp(r['harga'])} per unit).{kurang}", r["SKU"])


PISAH = re.compile(r"\?\s+(?=\w)|[?.,]?\s+(?:dan|serta|lalu|terus)\s+(?=(?:berapa|apa|bagaimana|kapan|kategori|riwayat|rekomendasi\w*|tampilkan|sebutkan|siapa|produk|daftar)\b)")
NOMOR = re.compile(r"\b(?:produk |barang )?(?:yang )?(?:(?:nomor|nomer|no\.?|urutan) (\d{1,2})|(?:ke-?\s?(\d{1,2})|(pertama|" + "|".join(URUTAN) + r"|terakhir)))\b(?! (?:terjual|restock|kali|dijual))")


# "5 mouse termurah" -> "5 produk mouse termurah"
SEBUT_JUMLAH = re.compile(rf"(?i)^((?:sebutkan |tampilkan |cari |carikan |kasih |berikan |list |daftar |apa )*){_N} (?!produk|barang|item|kategori|unit|pcs|buah|macam|hari|minggu|bulan|gb|tb|contoh|ulasan|review|rekomendasi|lokasi|kota|di\b|in\b)"
                          r"(?=\w.*\b(?:ter(?:murah|mahal|laris|baik|tinggi|rendah|banyak)|paling|di ?bawah|di ?atas|maksimal|minimal)\b)")


def pecah(tanya):
    """'harga X dan kategori apa saja yang ada' -> dua pertanyaan. Bagian yang merujuk ('dan berapa stoknya') tetap disatukan."""
    if BANDING.search(tanya.lower()):
        return [tanya]
    bagian = [b.strip() for b in PISAH.split(tanya) if b and b.strip()]
    hasil = bagian[:1]
    for b in bagian[1:]:
        if RUJUK.search(b.lower()) and not hasil[-1].endswith("?"):
            hasil[-1] += " dan " + b
        else:
            hasil.append(b)
    return hasil or [tanya]


def siapkan_semua(analisis, tanya, sku=None, daftar=()):
    """Dipakai aplikasi. Return (daftar (langsung | None, messages, konteks, bagian pertanyaan), sku baru, SKU di daftar terakhir)."""
    hasil, daftar = [], list(daftar or [])
    for q in pecah(tanya):
        q = re.sub(r"(?i)\b(rekomended|recommended|recommend|rekomend)\b", "rekomendasi", q)
        q = "kategori apa saja yang ada" if re.search(r"(?i)\b(toko|gadgethub|kalian|kamu)\b.*\b(jual\w*|menjual) apa", q) else q
        q = re.sub(r"(?i)\b(rata-rata|berapa|jumlah) bintang\b(?: ulasan)?", r"\1 rating", q)
        q = re.sub(r"(?i)^(?:apakah )?(.+?) lebih (\w+) (?:dari|daripada|dibanding(?:kan)?) (?!rp|\d)(.+)", r"lebih \2 mana \1 atau \3", q)
        q = re.sub(r"(?i)\b(riwayat|histori)(?: transaksi)?nya\b", "riwayat transaksi produk tersebut", q) if sku else q
        q = re.sub(r"(?i)\b(produk|barang|item) (?:yang )?best ?seller\b", r"\1 terlaris", q)
        q = SEBUT_JUMLAH.sub(r"\1\2 produk ", q)
        m = NOMOR.search(q.lower()) if daftar and not (TURUN.search(q.lower()) or NAIK.search(q.lower())) else None
        sisa = [w for w in kata(NOMOR.sub(" ", q.lower())) if w not in STOP and not BUANG.fullmatch(w)] if m else None
        if m and not sisa:  # "yang nomor 2 berapa stoknya?"
            i = len(daftar) if m.group(3) == "terakhir" else 1 if m.group(3) == "pertama" else URUTAN.get(m.group(3)) or int(m.group(1) or m.group(2))
            if 1 <= i <= len(daftar):
                sku = daftar[i - 1]
                q = (re.sub(r"\s+", " ", NOMOR.sub(" ", q.lower())).strip(" ?") + " produk tersebut").strip()
                q = q if re.search(r"harga|stok|rating|ulasan|jual|sentimen|status|kategori|lokasi|sku|omzet|review|riwayat|transaksi", q) else "info harga dan stok produk tersebut"
        k = analisis.jawab(q, sku)
        if k:
            langsung, pesan, sku = k["teks"], None, k["sku"] or sku
        else:
            langsung, pesan, sku, k = siapkan(analisis.toko, q, sku)
        d = k.get("data")
        if isinstance(d, pd.DataFrame) and "SKU" in d.columns and len(d) > 1:
            daftar = list(d["SKU"])
        hasil.append((langsung, pesan, k, q))
    return hasil, sku, daftar
