from pathlib import Path
import pandas as pd
import re


class Inventory:
    def __init__(self, products_path, transactions_path, review_path=None):
        self.products = pd.read_csv(products_path)
        self.transactions = pd.read_csv(transactions_path)
        self.review = pd.read_csv(review_path) if review_path is not None else None

        self.products["Nama_Produk"] = self.products["Nama_Produk"].fillna("").astype(str)
        self.products["Kategori"] = self.products["Kategori"].fillna("").astype(str)

        # Gabungkan rating/ulasan/sentimen berdasarkan NAMA PRODUK.
        # rating_penjualan.csv berisi 5.400 baris ulasan (data asal, sebelum dedup),
        # sedangkan products_stock.csv berisi 1.319 SKU, jadi tidak boleh
        # digabung berdasarkan urutan baris.
        if self.review is not None and "Product Name" in self.review.columns:
            rv = self.review.copy()
            rv["_key"] = rv["Product Name"].fillna("").astype(str).str.strip().str.lower()

            def _mode(s):
                m = s.dropna().mode()
                return m.iloc[0] if not m.empty else None

            agg = {}
            for col, fn in [
                ("Location", "first"), ("Overall Rating", "max"),
                ("Total Review", "max"), ("Customer Rating", "mean"),
                ("Customer Review", "first"), ("Sentiment", _mode), ("Emotion", _mode),
            ]:
                if col in rv.columns and col not in self.products.columns:
                    agg[col] = fn
            if agg:
                rv_agg = rv.groupby("_key").agg(agg).reset_index()
                self.products["_key"] = self.products["Nama_Produk"].str.strip().str.lower()
                self.products = (
                    self.products.merge(rv_agg, on="_key", how="left")
                    .drop(columns="_key")
                )

        # Normalisasi kolom ID produk agar tidak muncul KeyError
        if "Product_ID_Clean" not in self.products.columns and "Product_ID" in self.products.columns:
            self.products["Product_ID_Clean"] = self.products["Product_ID"]
        self.products["Product_ID_Clean"] = self.products["Product_ID_Clean"].astype(str)

        self.transactions["Tanggal"] = self.transactions["Tanggal"].astype(str)
        self.transactions["Jenis_Transaksi"] = self.transactions["Jenis_Transaksi"].astype(str).str.upper()

        # Pastikan kolom numerik penting bertipe angka
        num_cols = [
            "Total_Terjual_Asli", "Stok_Akhir_Sintetis", "Stok_Awal_Sintetis",
            "Total_Stock_In_Sintetis", "Total_Stock_Out_Sintetis",
            "Harga_IDR", "Overall Rating", "Total Review", "Customer Rating"
        ]
        for col in num_cols:
            if col in self.products.columns:
                self.products[col] = pd.to_numeric(self.products[col], errors="coerce").fillna(0)

    @staticmethod
    def _money(value):
        try:
            return "Rp{:,.0f}".format(float(value)).replace(",", ".")
        except (TypeError, ValueError):
            return str(value)

    def _filter_by_category(self, category=None):
        if category:
            return self.products[self.products["Kategori"].str.lower() == category.lower()].copy()
        return self.products.copy()

    def summary(self):
        return {
            "total_products": int(len(self.products)),
            "total_categories": int(self.products["Kategori"].nunique()),
            "total_stock": int(self.products["Stok_Akhir_Sintetis"].sum()),
            "low_stock_products": int((self.products["Stok_Akhir_Sintetis"] <= 10).sum()),
            "total_sold": int(self.products["Total_Terjual_Asli"].sum()) if "Total_Terjual_Asli" in self.products.columns else 0,
        }

    def detect_category(self, query):
        """Mencocokkan nama kategori yang disebut di dalam pertanyaan."""
        q = query.lower()
        categories = sorted(
            [c for c in self.products["Kategori"].dropna().unique() if c.strip()],
            key=len,
            reverse=True,
        )
        for cat in categories:
            if cat.lower() in q:
                return cat
        return None

    def category_summary(self, category):
        """Ringkasan stok dan penjualan untuk satu kategori."""
        cdf = self._filter_by_category(category)
        if cdf.empty:
            return None

        result = {
            "category": category,
            "total_products": int(len(cdf)),
            "total_stock": int(cdf["Stok_Akhir_Sintetis"].sum()),
            "low_stock_products": int((cdf["Stok_Akhir_Sintetis"] <= 10).sum()),
        }
        if "Stok_Awal_Sintetis" in cdf.columns:
            result["total_stok_awal"] = int(cdf["Stok_Awal_Sintetis"].sum())
        if "Total_Stock_In_Sintetis" in cdf.columns:
            result["total_stock_in"] = int(cdf["Total_Stock_In_Sintetis"].sum())
        if "Total_Stock_Out_Sintetis" in cdf.columns:
            result["total_stock_out"] = int(cdf["Total_Stock_Out_Sintetis"].sum())
        if "Total_Terjual_Asli" in cdf.columns:
            result["total_sold"] = int(cdf["Total_Terjual_Asli"].sum())
            result["avg_sold"] = float(cdf["Total_Terjual_Asli"].mean())
        return result

    def price_stats(self, category=None):
        """Statistik harga (rata-rata, termurah, termahal)."""
        df = self._filter_by_category(category)
        if df.empty or "Harga_IDR" not in df.columns:
            return None
        min_row = df.loc[df["Harga_IDR"].idxmin()]
        max_row = df.loc[df["Harga_IDR"].idxmax()]
        return {
            "avg": float(df["Harga_IDR"].mean()),
            "min_price": float(min_row["Harga_IDR"]),
            "min_name": min_row["Nama_Produk"],
            "max_price": float(max_row["Harga_IDR"]),
            "max_name": max_row["Nama_Produk"],
        }

    def top_rated_products(self, limit=3, category=None):
        """Produk dengan Overall Rating terbaik."""
        df = self._filter_by_category(category)
        if df.empty or "Overall Rating" not in df.columns:
            return None, 0.0
        avg_rating = float(df["Overall Rating"].mean())
        sort_cols = ["Overall Rating"]
        asc = [False]
        if "Total_Terjual_Asli" in df.columns:
            sort_cols.append("Total_Terjual_Asli")
            asc.append(False)
        cols = [c for c in ["Product_ID_Clean", "Nama_Produk", "Kategori", "Overall Rating", "Total Review", "Total_Terjual_Asli"] if c in df.columns]
        return df.sort_values(sort_cols, ascending=asc)[cols].head(limit), avg_rating

    def sentiment_summary(self, category=None):
        """Distribusi sentimen dan emosi pelanggan."""
        df = self._filter_by_category(category)
        if df.empty:
            return None
        result = {}
        if "Sentiment" in df.columns:
            result["sentiment_counts"] = df["Sentiment"].value_counts().to_dict()
        if "Emotion" in df.columns:
            emo_counts = df["Emotion"].value_counts().to_dict()
            result["emotion_counts"] = emo_counts
            result["dominant_emotion"] = next(iter(emo_counts)) if emo_counts else None
        return result if result else None

    def search_products(self, query, limit=8):
        q = query.lower().strip()
        stop = {
            "berapa", "jumlah", "stok", "akhir", "produk", "barang", "toko", "gadgethub",
            "store", "harga", "dengan", "untuk", "yang", "apa", "saja", "sebutkan",
            "tolong", "cari", "tampilkan", "transaksi", "riwayat", "penjualan",
            "tertinggi", "terlaris", "paling", "tinggi", "unit", "total", "ada", "di",
            "dan", "ini", "itu", "rating", "sentimen", "emosi", "ulasan", "review",
            "bagaimana", "terhadap", "pelanggan", "rata", "termahal", "termurah"
        }
        tokens = [x for x in re.findall(r"[a-zA-Z0-9]+", q) if len(x) > 2 and x not in stop]
        if not tokens:
            return self.products.head(0)
        name = self.products["Nama_Produk"].str.lower()
        mask = name.apply(lambda s: any(tok in s for tok in tokens))
        result = self.products[mask].copy()
        if result.empty:
            cat = self.products["Kategori"].str.lower()
            result = self.products[cat.apply(lambda s: any(tok in s for tok in tokens))].copy()
        return result.head(limit)

    def low_stock_products(self, limit=20, category=None):
        df = self._filter_by_category(category)
        cols = ["Product_ID_Clean", "Nama_Produk", "Stok_Akhir_Sintetis", "Status_Stok"]
        return (
            df[df["Stok_Akhir_Sintetis"] <= 10]
            .sort_values(["Stok_Akhir_Sintetis", "Nama_Produk"])[cols]
            .head(limit)
        )

    def top_selling_products(self, limit=10, category=None):
        """Ranking produk berdasarkan Total_Terjual_Asli (bisa difilter per kategori)."""
        df = self._filter_by_category(category)
        cols = ["Product_ID_Clean", "Nama_Produk", "Kategori", "Total_Terjual_Asli"]
        return (
            df.sort_values(["Total_Terjual_Asli", "Nama_Produk"], ascending=[False, True])[cols]
            .head(limit)
        )

    def retrieve_context(self, question):
        q = question.lower()
        chunks = []

        matched_cat = self.detect_category(question)
        is_stock_summary = any(k in q for k in [
            "total stok", "jumlah stok", "stok total", "stok toko",
            "ringkasan stok", "inventori", "inventory", "stok keseluruhan",
            "stok awal", "stok masuk", "stock in", "stok keluar", "katalog"
        ])
        is_top = any(k in q for k in [
            "terlaris", "penjualan tertinggi", "penjualan terbanyak",
            "paling laris", "produk dengan penjualan", "penjualan paling tinggi",
            "total penjualan"
        ])
        is_low = any(k in q for k in [
            "stok menipis", "low stock", "stok sedikit",
            "stok hampir habis", "stok terendah", "stok tinggal sedikit"
        ])
        is_price = any(k in q for k in [
            "rata-rata harga", "rata rata harga", "harga rata",
            "harga minimum", "harga maksimum", "harga terendah", "harga tertinggi",
            "termahal", "termurah", "rentang harga"
        ])
        is_rating = any(k in q for k in [
            "rating terbaik", "rating tertinggi", "rata-rata rating",
            "rata rata rating", "bintang", "ulasan terbaik"
        ])
        is_sentiment = any(k in q for k in [
            "distribusi sentimen", "sentimen produk", "sentimen ulasan",
            "distribusi emosi", "emosi pelanggan", "bagaimana sentimen"
        ])
        is_transaction = any(k in q for k in [
            "transaksi", "riwayat", "barang masuk", "stock in", "stock out", "sale"
        ])

        has_global_or_cat_intent = (
            is_stock_summary or is_top or is_low or is_price or is_rating or is_sentiment
        )

        # --- 1. RINGKASAN STOK, PENJUALAN & LOW STOCK ---
        if matched_cat and (is_stock_summary or is_top or is_low):
            cs = self.category_summary(matched_cat)
            if cs:
                lines = [
                    f"DATA RINGKASAN KATEGORI '{cs['category']}' (SUMBER CSV):",
                    f"- Jumlah produk: {cs['total_products']} produk",
                    f"- Total stok akhir: {cs['total_stock']} unit",
                    f"- Jumlah produk Low Stock (<= 10 unit): {cs['low_stock_products']} produk",
                ]
                if "total_stok_awal" in cs:
                    lines.append(f"- Total stok awal: {cs['total_stok_awal']} unit")
                if "total_stock_in" in cs:
                    lines.append(f"- Total stok masuk (STOCK_IN): {cs['total_stock_in']} unit")
                if "total_stock_out" in cs:
                    lines.append(f"- Total stok keluar (SALE): {cs['total_stock_out']} unit")
                if "total_sold" in cs:
                    lines.append(f"- Total penjualan (Total_Terjual_Asli): {cs['total_sold']} unit (rata-rata {cs['avg_sold']:.1f} unit/produk)")
                chunks.append("\n".join(lines))

            if is_top:
                ranking = self.top_selling_products(limit=5, category=matched_cat)
                chunks.append(f"TOP PRODUK TERLARIS DI KATEGORI '{matched_cat}':")
                for i, (_, r) in enumerate(ranking.iterrows(), 1):
                    chunks.append(f"{i}. {r['Nama_Produk']} | SKU: {r['Product_ID_Clean']} | Total terjual: {int(r['Total_Terjual_Asli'])} unit")

            if is_low:
                low = self.low_stock_products(limit=10, category=matched_cat)
                chunks.append(f"PRODUK LOW STOCK DI KATEGORI '{matched_cat}' (ambang <= 10 unit):")
                for _, r in low.iterrows():
                    chunks.append(f"- {r['Product_ID_Clean']} | {r['Nama_Produk']} | Stok: {int(r['Stok_Akhir_Sintetis'])} unit")
        else:
            if is_stock_summary:
                s = self.summary()
                chunks.append(
                    "DATA RINGKASAN INVENTORI (SUMBER CSV):\n"
                    f"Jumlah SKU unik: {s['total_products']} ({s['total_categories']} kategori)\n"
                    f"Total stok akhir seluruh SKU: {s['total_stock']} unit\n"
                    f"Jumlah SKU dengan stok <= 10 unit: {s['low_stock_products']} SKU."
                )

            if is_top:
                ranking = self.top_selling_products(limit=10)
                total_sold_all = int(self.products["Total_Terjual_Asli"].sum())
                chunks.append(
                    f"TOTAL PENJUALAN SELURUH TOKO (Total_Terjual_Asli): {total_sold_all} unit\n"
                    "TOP 10 PRODUK BERDASARKAN Total_Terjual_Asli:"
                )
                for i, (_, r) in enumerate(ranking.iterrows(), 1):
                    chunks.append(
                        f"{i}. {r['Nama_Produk']} | Kategori: {r['Kategori']} | "
                        f"SKU: {r['Product_ID_Clean']} | Total terjual: {int(r['Total_Terjual_Asli'])} unit"
                    )

            if is_low:
                low = self.low_stock_products(limit=20)
                chunks.append("PRODUK LOW STOCK (ambang <= 10 unit):")
                for _, r in low.iterrows():
                    chunks.append(f"- {r['Product_ID_Clean']} | {r['Nama_Produk']} | Stok: {int(r['Stok_Akhir_Sintetis'])} unit")

        # --- 2. STATISTIK HARGA ---
        if is_price:
            ps = self.price_stats(category=matched_cat)
            if ps:
                scope = f"KATEGORI '{matched_cat}'" if matched_cat else "SELURUH TOKO"
                chunks.append(
                    f"STATISTIK HARGA {scope}:\n"
                    f"- Rata-rata harga: {self._money(ps['avg'])}\n"
                    f"- Produk termurah: {ps['min_name']} ({self._money(ps['min_price'])})\n"
                    f"- Produk termahal: {ps['max_name']} ({self._money(ps['max_price'])})"
                )

        # --- 3. RATING TERBAIK ---
        if is_rating:
            top_r, avg_r = self.top_rated_products(limit=3, category=matched_cat)
            if top_r is not None:
                scope = f"KATEGORI '{matched_cat}'" if matched_cat else "SELURUH TOKO"
                lines = [
                    f"STATISTIK RATING {scope}:",
                    f"- Rata-rata Overall Rating: {avg_r:.2f} / 5.0",
                    "- Produk dengan rating terbaik:",
                ]
                for i, (_, r) in enumerate(top_r.iterrows(), 1):
                    lines.append(
                        f"  {i}. {r['Nama_Produk']} | Overall Rating: {r['Overall Rating']} | "
                        f"Total terjual: {int(r.get('Total_Terjual_Asli', 0))} unit"
                    )
                chunks.append("\n".join(lines))

        # --- 4. SENTIMEN & EMOSI ---
        if is_sentiment:
            ss = self.sentiment_summary(category=matched_cat)
            if ss:
                scope = f"KATEGORI '{matched_cat}'" if matched_cat else "SELURUH TOKO"
                lines = [f"DISTRIBUSI SENTIMEN & EMOSI {scope}:"]
                if "sentiment_counts" in ss:
                    sent_str = ", ".join([f"{k}: {v}" for k, v in ss["sentiment_counts"].items()])
                    lines.append(f"- Sentimen: {sent_str}")
                if "emotion_counts" in ss:
                    emo_str = ", ".join([f"{k}: {v}" for k, v in ss["emotion_counts"].items()])
                    lines.append(f"- Emosi: {emo_str} (Dominan: {ss.get('dominant_emotion')})")
                chunks.append("\n".join(lines))

        # --- 5. PENCARIAN PRODUK SPESIFIK ---
        if not has_global_or_cat_intent:
            matches = self.search_products(question, limit=8)
            if not matches.empty:
                chunks.append("DATA PRODUK YANG COCOK:")
                for _, r in matches.iterrows():
                    parts = [
                        f"SKU {r['Product_ID_Clean']}",
                        r["Nama_Produk"],
                        f"Kategori: {r['Kategori']}",
                        f"Harga: {self._money(r['Harga_IDR'])}",
                        f"Stok akhir: {int(r['Stok_Akhir_Sintetis'])} unit",
                        f"Status: {r['Status_Stok']}",
                    ]
                    if "Total_Terjual_Asli" in r:
                        parts.append(f"Total terjual: {int(r['Total_Terjual_Asli'])} unit")
                    if "Overall Rating" in r:
                        parts.append(f"Rating: {r['Overall Rating']} ({int(r.get('Total Review', 0))} ulasan)")
                    if "Sentiment" in r:
                        parts.append(f"Sentimen: {r['Sentiment']}")
                    if "Emotion" in r:
                        parts.append(f"Emosi: {r['Emotion']}")
                    chunks.append("- " + " | ".join(parts))
            else:
                chunks.append("Produk spesifik tidak ditemukan di katalog. Jangan menebak.")

        # --- 6. DATA TRANSAKSI ---
        if is_transaction:
            total_trx_sale = int((self.transactions["Jenis_Transaksi"] == "SALE").sum())
            total_trx_in = int((self.transactions["Jenis_Transaksi"] == "STOCK_IN").sum())
            chunks.append(
                f"RINGKASAN TRANSAKSI: Total {len(self.transactions)} catatan "
                f"(SALE: {total_trx_sale}, STOCK_IN: {total_trx_in})."
            )
            matches = self.search_products(question, limit=8)
            if not matches.empty:
                ids = matches["Product_ID_Clean"].tolist()
                tx = self.transactions[self.transactions["Product_ID"].isin(ids)]
            else:
                tx = self.transactions
            tx = tx.sort_values("Tanggal", ascending=False).head(12)
            chunks.append("TRANSAKSI TERBARU:")
            for _, r in tx.iterrows():
                chunks.append(
                    f"- {r['Tanggal']} | {r['Product_ID']} | {r['Nama_Produk']} | "
                    f"{r['Jenis_Transaksi']} | {int(r['Jumlah'])} unit"
                )

        if not chunks:
            chunks.append("Tidak ada data relevan. Sampaikan bahwa data belum tersedia dan jangan mengarang.")
        return "\n".join(chunks)