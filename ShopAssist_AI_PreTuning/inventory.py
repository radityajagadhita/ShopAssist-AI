from pathlib import Path
import pandas as pd
import re

class Inventory:
    def __init__(self, products_path, transactions_path):
        self.products = pd.read_csv(products_path)
        self.transactions = pd.read_csv(transactions_path)
        self.products["Nama_Produk"] = self.products["Nama_Produk"].fillna("").astype(str)
        self.products["Kategori"] = self.products["Kategori"].fillna("").astype(str)
        self.transactions["Tanggal"] = self.transactions["Tanggal"].astype(str)
        self.transactions["Jenis_Transaksi"] = self.transactions["Jenis_Transaksi"].astype(str).str.upper()

    @staticmethod
    def _money(value):
        try:
            return "Rp{:,.0f}".format(float(value)).replace(",", ".")
        except (TypeError, ValueError):
            return str(value)

    def summary(self):
        return {
            "total_products": int(len(self.products)),
            "total_stock": int(self.products["Stok_Akhir_Sintetis"].fillna(0).sum()),
            "low_stock_products": int((self.products["Stok_Akhir_Sintetis"] <= 10).sum()),
        }

    def search_products(self, query, limit=8):
        q = query.lower().strip()
        # Remove generic question words; only meaningful product terms remain.
        stop = {"berapa","jumlah","stok","akhir","produk","barang","toko","gadgethub","store","harga","dengan","untuk","yang","apa","saja","sebutkan","tolong","cari","tampilkan","transaksi","riwayat","penjualan","tertinggi","terlaris","paling","tinggi","unit","total","ada","di","dan","ini","itu"}
        tokens = [x for x in re.findall(r"[a-zA-Z0-9]+", q) if len(x)>2 and x not in stop]
        if not tokens:
            return self.products.head(0)
        name = self.products["Nama_Produk"].str.lower()
        mask = name.apply(lambda s: any(tok in s for tok in tokens))
        result = self.products[mask].copy()
        if result.empty:
            cat = self.products["Kategori"].str.lower()
            result = self.products[cat.apply(lambda s: any(tok in s for tok in tokens))].copy()
        return result.head(limit)

    def low_stock_products(self, limit=20):
        cols=["Product_ID_Clean","Nama_Produk","Stok_Akhir_Sintetis","Status_Stok"]
        return (self.products[self.products["Stok_Akhir_Sintetis"]<=10]
                .sort_values(["Stok_Akhir_Sintetis","Nama_Produk"])[cols].head(limit))

    
    def top_selling_products(self, limit=10):
        """Ranking produk berdasarkan total unit transaksi SALE."""

        sales = self.transactions[
            self.transactions["Jenis_Transaksi"].str.upper() == "SALE"
        ].copy()

        # Samakan nama kolom ID untuk menghindari
        # perbedaan ID produk dengan katalog.
        sales["Product_ID"] = sales["Product_ID"].astype(str)
        self.products["Product_ID_Clean"] = (
            self.products["Product_ID_Clean"].astype(str)
        )

        # Gunakan katalog sebagai sumber nama produk resmi.
        product_master = self.products[
            ["Product_ID_Clean", "Nama_Produk"]
        ].drop_duplicates("Product_ID_Clean")

        sales = sales.merge(
            product_master,
            left_on="Product_ID",
            right_on="Product_ID_Clean",
            how="inner",
            suffixes=("_transaksi", "_master")
        )

        ranking = (
            sales.groupby(
                ["Product_ID", "Nama_Produk_master"],
                as_index=False
            )["Jumlah"]
            .sum()
            .rename(columns={
                "Nama_Produk_master": "Nama_Produk",
                "Jumlah": "Total_Terjual_Sintetis"
            })
            .sort_values(
                ["Total_Terjual_Sintetis", "Nama_Produk"],
                ascending=[False, True]
            )
        )

        return ranking.head(limit)


    def retrieve_context(self, question):
        q=question.lower()
        chunks=[]
        is_stock_summary=any(k in q for k in ["total stok","jumlah stok","stok total","stok toko","ringkasan stok","inventori","inventory","stok keseluruhan"])
        is_top=any(k in q for k in ["terlaris","penjualan tertinggi","penjualan terbanyak","paling laris","produk dengan penjualan","penjualan paling tinggi"])
        is_low=any(k in q for k in ["stok menipis","low stock","stok sedikit","stok hampir habis","stok terendah","stok tinggal sedikit"])
        is_transaction=any(k in q for k in ["transaksi","riwayat","barang masuk","stock in","stock out"])

        if is_stock_summary:
            s=self.summary()
            chunks.append("DATA RINGKASAN INVENTORI (SUMBER CSV):\n"
                f"Jumlah SKU unik: {s['total_products']}\nTotal stok akhir seluruh SKU: {s['total_stock']} unit\n"
                f"Jumlah SKU dengan stok <= 10 unit: {s['low_stock_products']} SKU.")

        if is_top:
            ranking=self.top_selling_products(10)
            chunks.append("TOP 10 PRODUK BERDASARKAN TOTAL UNIT SALE SINTETIS (SKU SUDAH DIGABUNG):")
            for i,(_,r) in enumerate(ranking.iterrows(),1):
                chunks.append(f"{i}. {r['Nama_Produk']} | SKU: {r['Product_ID']} | Total terjual: {int(r['Total_Terjual_Sintetis'])} unit")

        if is_low:
            low=self.low_stock_products(20)
            chunks.append("PRODUK LOW STOCK (ambang <= 10 unit):")
            for _,r in low.iterrows():
                chunks.append(f"- {r['Product_ID_Clean']} | {r['Nama_Produk']} | Stok: {int(r['Stok_Akhir_Sintetis'])} unit")

        # For specific product lookup, skip generic inventory/ranking queries.
        if not (is_stock_summary or is_top or is_low):
            matches=self.search_products(question,limit=8)
            if not matches.empty:
                chunks.append("DATA PRODUK YANG COCOK:")
                for _,r in matches.iterrows():
                    chunks.append(f"- SKU {r['Product_ID_Clean']} | {r['Nama_Produk']} | Kategori: {r['Kategori']} | Harga: {self._money(r['Harga_IDR'])} | Stok akhir: {int(r['Stok_Akhir_Sintetis'])} unit | Status: {r['Status_Stok']}")
            else:
                chunks.append("Produk spesifik tidak ditemukan di katalog. Jangan menebak.")

        if is_transaction:
            matches=self.search_products(question,limit=8)
            if not matches.empty:
                ids=matches['Product_ID_Clean'].tolist()
                tx=self.transactions[self.transactions['Product_ID'].isin(ids)]
            else:
                tx=self.transactions
            tx=tx.sort_values('Tanggal',ascending=False).head(12)
            chunks.append("TRANSAKSI TERBARU:")
            for _,r in tx.iterrows():
                chunks.append(f"- {r['Tanggal']} | {r['Product_ID']} | {r['Nama_Produk']} | {r['Jenis_Transaksi']} | {int(r['Jumlah'])} unit")
        if not chunks:
            chunks.append("Tidak ada data relevan. Sampaikan bahwa data belum tersedia dan jangan mengarang.")
        return "\n".join(chunks)
