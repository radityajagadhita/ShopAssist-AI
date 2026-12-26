import pandas as pd
import json
import random

random.seed(42)

stock_df = pd.read_csv('../ShopAssist_AI_PreTuning/data/products_stock.csv')
trx_df = pd.read_csv('../ShopAssist_AI_PreTuning/data/stock_transactions.csv')
prd_df = pd.read_csv('../ShopAssist_AI_PreTuning/data/rating_penjualan.csv')

# Merge stock and prd_df by index since both have 5400 rows in same order
merged_df = pd.concat([stock_df.reset_index(drop=True), prd_df[['Location', 'Overall Rating', 'Total Review', 'Customer Rating', 'Customer Review', 'Sentiment', 'Emotion']].reset_index(drop=True)], axis=1)

conversations = []

def add_conv(q, a):
    conversations.append({
        "conversations": [
            {"from": "human", "value": q},
            {"from": "gpt", "value": a}
        ]
    })

def fmt_rp(val):
    return f"Rp{int(round(val)):,}".replace(",", ".")

def fmt_num(val):
    return f"{int(round(val)):,}".replace(",", ".")

# --- 0. BASELINE QUESTIONS (8 items) ---
total_stok = stock_df['Stok_Akhir_Sintetis'].sum()
total_produk = len(stock_df)
low_stock_df = stock_df[stock_df['Status_Stok'] == 'Low Stock']
top10_sold = stock_df.sort_values(by='Total_Terjual_Asli', ascending=False).head(10)
top1_sold = top10_sold.iloc[0]

add_conv("Berapa jumlah stok total toko?", f"Total stok akhir seluruh produk di toko saat ini adalah {fmt_num(total_stok)} unit dari total {fmt_num(total_produk)} produk dalam katalog.")
add_conv("Berapa jumlah produk dalam katalog?", f"Jumlah produk yang terdaftar dalam katalog toko adalah {fmt_num(total_produk)} produk yang tersebar dalam {stock_df['Kategori'].nunique()} kategori.")

low_stock_sample = ", ".join(low_stock_df['Nama_Produk'].head(5).tolist())
add_conv("Produk apa saja yang stoknya tinggal sedikit?", f"Terdapat {fmt_num(len(low_stock_df))} produk dengan status 'Low Stock' (stok tinggal sedikit). Beberapa contohnya antara lain: {low_stock_sample}.")

top10_list = "\n".join([f"{i+1}. {r['Nama_Produk']} ({fmt_num(r['Total_Terjual_Asli'])} terjual)" for i, (_, r) in enumerate(top10_sold.iterrows())])
add_conv("Sebutkan 10 produk dengan penjualan tertinggi.", f"Berikut adalah 10 produk dengan penjualan tertinggi di toko:\n{top10_list}")

add_conv("Produk apa yang paling banyak terjual?", f"Produk yang paling banyak terjual adalah {top1_sold['Nama_Produk']} dari kategori {top1_sold['Kategori']} dengan total penjualan sebanyak {fmt_num(top1_sold['Total_Terjual_Asli'])} unit.")

ssd_row = stock_df[stock_df['Nama_Produk'].str.contains('SSD Midasforce 128', case=False, na=False)]
if len(ssd_row) > 0:
    r = ssd_row.iloc[0]
    add_conv("Berapa stok akhir produk SSD Midasforce 128 Gb?", f"Stok akhir produk {r['Nama_Produk']} adalah {fmt_num(r['Stok_Akhir_Sintetis'])} unit dengan status stok '{r['Status_Stok']}'.")
    add_conv("Berapa harga produk tersebut?", f"Harga produk {r['Nama_Produk']} adalah {fmt_rp(r['Harga_IDR'])}.")
else:
    add_conv("Berapa stok akhir produk SSD Midasforce 128 Gb?", "Produk SSD Midasforce 128 Gb tidak ditemukan secara persis dalam katalog saat ini.")
    add_conv("Berapa harga produk tersebut?", "Informasi harga tidak tersedia karena produk SSD Midasforce 128 Gb tidak ditemukan dalam katalog.")

add_conv("Jelaskan perbedaan STOCK_IN dan SALE.", "Pada data transaksi toko, 'STOCK_IN' adalah transaksi penambahan stok barang masuk (restock) ke dalam inventaris toko, sedangkan 'SALE' adalah transaksi penjualan barang kepada pelanggan yang mengurangi jumlah stok akhir produk.")

# Precompute category stats
categories = sorted(merged_df['Kategori'].dropna().unique().tolist())

# --- 1. GROUP: JUMLAH STOK BARANG (TOTAL / KATEGORI / PRODUK) ---
# Total stock status breakdown
status_counts = stock_df['Status_Stok'].value_counts().to_dict()
for status, cnt in status_counts.items():
    add_conv(f"Berapa jumlah produk dengan status stok {status}?", f"Saat ini terdapat {fmt_num(cnt)} produk dalam katalog yang memiliki status stok '{status}'.")

for cat in categories:
    cdf = merged_df[merged_df['Kategori'] == cat]
    c_stok = cdf['Stok_Akhir_Sintetis'].sum()
    c_awal = cdf['Stok_Awal_Sintetis'].sum()
    c_in = cdf['Total_Stock_In_Sintetis'].sum()
    c_out = cdf['Total_Stock_Out_Sintetis'].sum()
    c_cnt = len(cdf)
    c_low = (cdf['Status_Stok'] == 'Low Stock').sum()
    add_conv(f"Berapa jumlah stok barang pada kategori {cat}?", f"Total stok akhir untuk kategori {cat} adalah {fmt_num(c_stok)} unit dari {fmt_num(c_cnt)} produk.")
    add_conv(f"Berapa total stok awal dan stok masuk di kategori {cat}?", f"Untuk kategori {cat}, total stok awal adalah {fmt_num(c_awal)} unit, total stok masuk (STOCK_IN) adalah {fmt_num(c_in)} unit, dan total stok keluar (SALE) adalah {fmt_num(c_out)} unit.")
    add_conv(f"Ada berapa produk dengan status Low Stock di kategori {cat}?", f"Di kategori {cat}, terdapat {fmt_num(c_low)} produk yang saat ini berstatus Low Stock.")

# --- 2. GROUP: JUMLAH PENJUALAN PRODUK (TOTAL / KATEGORI) ---
total_sold_all = merged_df['Total_Terjual_Asli'].sum()
total_trx_sale = (trx_df['Jenis_Transaksi'] == 'SALE').sum()
total_trx_in = (trx_df['Jenis_Transaksi'] == 'STOCK_IN').sum()
add_conv("Berapa total penjualan seluruh produk di toko?", f"Total unit produk yang terjual di seluruh toko adalah {fmt_num(total_sold_all)} unit.")
add_conv("Berapa total transaksi penjualan (SALE) dan stok masuk (STOCK_IN)?", f"Dari total {fmt_num(len(trx_df))} catatan transaksi, terdapat {fmt_num(total_trx_sale)} transaksi penjualan (SALE) dan {fmt_num(total_trx_in)} transaksi penambahan stok (STOCK_IN).")

for cat in categories:
    cdf = merged_df[merged_df['Kategori'] == cat]
    c_sold = cdf['Total_Terjual_Asli'].sum()
    c_avg_sold = cdf['Total_Terjual_Asli'].mean()
    top_c = cdf.sort_values(by='Total_Terjual_Asli', ascending=False).iloc[0]
    add_conv(f"Berapa total penjualan produk pada kategori {cat}?", f"Total penjualan produk pada kategori {cat} mencapai {fmt_num(c_sold)} unit dengan rata-rata {c_avg_sold:.1f} unit per produk.")
    add_conv(f"Produk apa yang paling laris di kategori {cat}?", f"Produk paling laris di kategori {cat} adalah {top_c['Nama_Produk']} dengan total penjualan sebanyak {fmt_num(top_c['Total_Terjual_Asli'])} unit.")

# --- 3. GROUP: HARGA PRODUK (TOTAL / KATEGORI) ---
add_conv("Berapa rata-rata, harga minimum, dan harga maksimum produk di toko?", f"Di seluruh katalog toko, rata-rata harga produk adalah {fmt_rp(merged_df['Harga_IDR'].mean())}, harga terendah {fmt_rp(merged_df['Harga_IDR'].min())}, dan harga tertinggi {fmt_rp(merged_df['Harga_IDR'].max())}.")

for cat in categories:
    cdf = merged_df[merged_df['Kategori'] == cat]
    c_min = cdf.loc[cdf['Harga_IDR'].idxmin()]
    c_max = cdf.loc[cdf['Harga_IDR'].idxmax()]
    add_conv(f"Berapa rata-rata harga produk pada kategori {cat}?", f"Rata-rata harga produk di kategori {cat} adalah {fmt_rp(cdf['Harga_IDR'].mean())}, dengan rentang dari {fmt_rp(c_min['Harga_IDR'])} hingga {fmt_rp(c_max['Harga_IDR'])}.")
    add_conv(f"Apa produk termahal di kategori {cat}?", f"Produk termahal di kategori {cat} adalah {c_max['Nama_Produk']} dengan harga {fmt_rp(c_max['Harga_IDR'])}.")
    add_conv(f"Apa produk termurah di kategori {cat}?", f"Produk termurah di kategori {cat} adalah {c_min['Nama_Produk']} dengan harga {fmt_rp(c_min['Harga_IDR'])}.")

# --- 4. GROUP: RATING TERBAIK (TOTAL / KATEGORI) ---
add_conv("Berapa rata-rata rating keseluruhan produk di toko?", f"Rata-rata Overall Rating seluruh produk di toko adalah {merged_df['Overall Rating'].mean():.2f} dari skala 5.0.")
best_overall = merged_df.sort_values(by=['Overall Rating', 'Total_Terjual_Asli'], ascending=[False, False]).head(3)
best_list = ", ".join([f"{r['Nama_Produk']} (rating {r['Overall Rating']}, terjual {fmt_num(r['Total_Terjual_Asli'])})" for _, r in best_overall.iterrows()])
add_conv("Sebutkan 3 produk dengan rating terbaik di toko.", f"Berikut 3 produk dengan rating terbaik dan penjualan tertinggi: {best_list}.")

for cat in categories:
    cdf = merged_df[merged_df['Kategori'] == cat]
    best_c = cdf.sort_values(by=['Overall Rating', 'Total_Terjual_Asli'], ascending=[False, False]).iloc[0]
    add_conv(f"Produk apa yang memiliki rating terbaik di kategori {cat}?", f"Produk dengan rating terbaik di kategori {cat} adalah {best_c['Nama_Produk']} dengan Overall Rating {best_c['Overall Rating']} dan total terjual {fmt_num(best_c['Total_Terjual_Asli'])} unit.")
    add_conv(f"Berapa rata-rata rating produk di kategori {cat}?", f"Rata-rata Overall Rating untuk produk di kategori {cat} adalah {cdf['Overall Rating'].mean():.2f}.")

# --- 5. GROUP: SENTIMEN PRODUK (TOTAL / KATEGORI) ---
sent_all = merged_df['Sentiment'].value_counts().to_dict()
sent_str = ", ".join([f"{k}: {fmt_num(v)} ulasan" for k, v in sent_all.items()])
add_conv("Bagaimana distribusi sentimen ulasan produk di seluruh toko?", f"Distribusi sentimen ulasan produk di seluruh toko adalah: {sent_str}.")

emo_all = merged_df['Emotion'].value_counts().to_dict()
emo_str = ", ".join([f"{k}: {fmt_num(v)}" for k, v in emo_all.items()])
add_conv("Bagaimana distribusi emosi pelanggan terhadap produk di toko?", f"Distribusi emosi pelanggan berdasarkan ulasan di toko adalah: {emo_str}.")

for cat in categories:
    cdf = merged_df[merged_df['Kategori'] == cat]
    cs = cdf['Sentiment'].value_counts().to_dict()
    cs_str = ", ".join([f"{k}: {fmt_num(v)}" for k, v in cs.items()])
    ce = cdf['Emotion'].value_counts().idxmax()
    add_conv(f"Bagaimana sentimen produk pada kategori {cat}?", f"Pada kategori {cat}, distribusi sentimen ulasan adalah {cs_str}. Emosi yang paling dominan adalah {ce}.")

# --- FILL UP TO EXACTLY 500 CONVERSATIONS WITH SPECIFIC PRODUCT QA ---
# Sample distinct products to create balanced QA across the 5 groups until len == 500
sampled_indices = list(range(len(merged_df)))
random.shuffle(sampled_indices)

templates = [
    ("stok", lambda r: (
        f"Berapa stok akhir produk {r['Nama_Produk']}?",
        f"Stok akhir produk {r['Nama_Produk']} (ID: {r['Product_ID']}, kategori: {r['Kategori']}) adalah {fmt_num(r['Stok_Akhir_Sintetis'])} unit dengan status '{r['Status_Stok']}'."
    )),
    ("penjualan", lambda r: (
        f"Berapa jumlah penjualan produk {r['Nama_Produk']}?",
        f"Produk {r['Nama_Produk']} dalam kategori {r['Kategori']} telah terjual sebanyak {fmt_num(r['Total_Terjual_Asli'])} unit."
    )),
    ("harga", lambda r: (
        f"Berapa harga produk {r['Nama_Produk']}?",
        f"Harga produk {r['Nama_Produk']} adalah {fmt_rp(r['Harga_IDR'])}."
    )),
    ("rating", lambda r: (
        f"Berapa rating produk {r['Nama_Produk']}?",
        f"Produk {r['Nama_Produk']} memiliki Overall Rating {r['Overall Rating']} dari {fmt_num(r['Total Review'])} ulasan."
    )),
    ("sentimen", lambda r: (
        f"Bagaimana sentimen pelanggan terhadap produk {r['Nama_Produk']}?",
        f"Berdasarkan ulasan pada dataset, produk {r['Nama_Produk']} memiliki sentimen '{r['Sentiment']}' dengan emosi '{r['Emotion']}' (rating pelanggan {r['Customer Rating']}/5)."
    ))
]

idx_ptr = 0
t_ptr = 0
seen_q = set(c['conversations'][0]['value'] for c in conversations)

while len(conversations) < 300 and idx_ptr < len(sampled_indices):
    row = merged_df.iloc[sampled_indices[idx_ptr]]
    idx_ptr += 1
    _, fn = templates[t_ptr % len(templates)]
    t_ptr += 1
    q, a = fn(row)
    if q not in seen_q:
        seen_q.add(q)
        add_conv(q, a)

print("Total generated conversations:", len(conversations))

# Save as JSON and JSONL
with open('dataset_finetuning_300.json', 'w', encoding='utf-8') as f:
    json.dump(conversations, f, ensure_ascii=False, indent=2)

with open('dataset_finetuning_300.jsonl', 'w', encoding='utf-8') as f:
    for item in conversations:
        f.write(json.dumps(item, ensure_ascii=False) + '\n')

print("Saved dataset_finetuning_300.json and dataset_finetuning_300.jsonl successfully.")