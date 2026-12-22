from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inventory import Inventory

ROOT = Path(__file__).resolve().parents[1]

def test_inventory_loads():
    inv = Inventory(ROOT / "data/products_stock.csv", ROOT / "data/stock_transactions.csv")
    assert len(inv.products) > 0
    assert len(inv.transactions) > 0

def test_stock_summary():
    inv = Inventory(ROOT / "data/products_stock.csv", ROOT / "data/stock_transactions.csv")
    summary = inv.summary()
    assert summary["total_products"] == len(inv.products)
    assert summary["total_stock"] >= 0
