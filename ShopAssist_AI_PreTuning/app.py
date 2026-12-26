
import os
import streamlit as st
from pathlib import Path
from inventory import Inventory
from ollama_client import chat_with_ollama

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"


def load_env(path):
    """Baca file .env sederhana (KEY=VALUE) ke os.environ."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env(ROOT / ".env")
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")

st.set_page_config(
    page_title="ShopAssist AI",
    page_icon="🛍️",
    layout="wide"
)

st.title("🛍️ ShopAssist AI")
st.caption("Asisten toko elektronik — Base Model / Before Fine-Tuning")


@st.cache_resource
def load_inventory():
    return Inventory(
        products_path=DATA_DIR / "products_stock.csv",
        transactions_path=DATA_DIR / "stock_transactions.csv",
        review_path=DATA_DIR / "rating_penjualan.csv",
    )


inventory = load_inventory()


def deterministic_answer(question):
    """
    Jawaban faktual dihitung langsung oleh Python.
    Tidak menyerahkan angka inventori kepada LLM.
    """
    q = question.lower().strip()

    # 1. Ringkasan stok
    stock_keywords = [
        "total stok", "jumlah stok", "stok total",
        "stok toko", "ringkasan stok",
        "stok keseluruhan", "jumlah seluruh stok"
    ]

    if any(k in q for k in stock_keywords):
        s = inventory.summary()

        return (
            f"**Ringkasan inventori GadgetHub Store:**\n\n"
            f"- Jumlah produk: {s['total_products']:,} SKU\n"
            f"- Total stok akhir: {s['total_stock']:,} unit\n"
            f"- Produk low stock: {s['low_stock_products']:,} SKU\n\n"
            f"Data dihitung langsung dari katalog inventori."
        )

    # 2. Produk terlaris
    top_keywords = [
        "terlaris", "penjualan tertinggi",
        "penjualan terbanyak", "paling laris",
        "produk dengan penjualan",
        "produk terlaris"
    ]

    if any(k in q for k in top_keywords):
        top = inventory.top_selling_products(10)

        if top.empty:
            return "Belum tersedia data transaksi penjualan."

        lines = [
            "**10 produk dengan penjualan tertinggi:**\n"
        ]

        for i, (_, row) in enumerate(top.iterrows(), 1):
            lines.append(
                f"{i}. **{row['Nama_Produk']}** "
                f"(SKU: {row['Product_ID_Clean']}) — "
                f"{int(row['Total_Terjual_Asli']):,} unit"
            )

        lines.append(
            "\n*Peringkat dihitung berdasarkan kolom "
            "Total_Terjual_Asli di products_stock.csv.*"
        )

        return "\n".join(lines)

    # 3. Produk low stock
    low_keywords = [
        "low stock", "stok menipis",
        "stok sedikit", "stok hampir habis",
        "stok tinggal sedikit", "stok terendah"
    ]

    if any(k in q for k in low_keywords):
        low = inventory.low_stock_products(20)

        if low.empty:
            return "Tidak ada produk dengan stok maksimal 10 unit."

        lines = [
            "**Daftar produk dengan stok maksimal 10 unit:**\n"
        ]

        for i, (_, row) in enumerate(low.iterrows(), 1):
            lines.append(
                f"{i}. **{row['Nama_Produk']}** "
                f"(SKU: {row['Product_ID_Clean']}) — "
                f"{int(row['Stok_Akhir_Sintetis'])} unit"
            )

        lines.append(
            f"\nDitemukan {len(low)} produk dalam daftar yang ditampilkan."
        )

        return "\n".join(lines)

    return None


with st.sidebar:
    st.header("Pengaturan")

    model_name = st.text_input(
        "Model Ollama",
        value=DEFAULT_MODEL
    )

    st.caption(
        "Pastikan Ollama sudah berjalan "
        "dan model sudah di-pull."
    )

    st.divider()
    st.subheader("Data terhubung")

    st.write(f"Produk: **{len(inventory.products):,}**")
    st.write(f"Transaksi: **{len(inventory.transactions):,}**")
    st.write(f"Ulasan: **{len(inventory.review):,}**")

    st.caption(
        "Data stok dan transaksi bersifat sintetis."
    )

    if st.button("Bersihkan percakapan"):
        st.session_state.messages = []
        st.rerun()


if "messages" not in st.session_state:
    st.session_state.messages = []


with st.expander("Ringkasan inventori", expanded=False):
    summary = inventory.summary()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Jumlah produk",
        f"{summary['total_products']:,}"
    )

    c2.metric(
        "Total unit stok",
        f"{summary['total_stock']:,}"
    )

    c3.metric(
        "Produk low stock",
        f"{summary['low_stock_products']:,}"
    )

    st.dataframe(
        inventory.low_stock_products(10),
        use_container_width=True,
        hide_index=True
    )


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


prompt = st.chat_input(
    "Tanyakan produk, stok, atau riwayat transaksi..."
)

if prompt:

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.spinner("Menyusun jawaban..."):

            try:
                # Coba jawab menggunakan perhitungan Python
                answer = deterministic_answer(prompt)

                # Jika pertanyaan bukan pertanyaan faktual
                # yang ditangani Python, gunakan LLM.
                if answer is None:

                    context = inventory.retrieve_context(prompt)

                    history = st.session_state.messages[-8:-1]

                    answer = chat_with_ollama(
                        model=model_name,
                        user_message=prompt,
                        context=context,
                        history=history
                    )

            except Exception as exc:

                answer = (
                    "Terjadi kesalahan ketika memproses pertanyaan.\n\n"
                    f"Detail: `{exc}`"
                )

            st.markdown(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })
