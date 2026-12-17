import sqlite3
from typing import List, Dict

DB_PATH = "kitchen.db"


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS inventory (
            name TEXT PRIMARY KEY,
            quantity REAL NOT NULL,
            unit TEXT NOT NULL,
            min_threshold REAL NOT NULL DEFAULT 1.0,
            calories_per_unit REAL NOT NULL DEFAULT 50.0
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS shopping_list (
            name TEXT PRIMARY KEY,
            needed_qty REAL NOT NULL,
            unit TEXT NOT NULL
        )
    """)

    # Seed sample initial stock if the inventory table is empty
    cur.execute("SELECT COUNT(*) FROM inventory")
    if cur.fetchone()[0] == 0:
        sample_items = [
            ("Paneer", 250.0, "g", 100.0, 2.65),      # ~2.65 kcal per gram
            ("Tomato", 3.0, "pcs", 1.0, 22.0),
            ("Onion", 2.0, "pcs", 1.0, 40.0),
            ("Green chilies", 4.0, "pcs", 1.0, 6.0),
            ("Milk", 0.0, "L", 0.5, 600.0),
        ]
        cur.executemany(
            "INSERT INTO inventory (name, quantity, unit, min_threshold, calories_per_unit) VALUES (?, ?, ?, ?, ?)",
            sample_items,
        )
        _sync_shopping_list(cur)

    conn.commit()
    conn.close()
    
def _sync_shopping_list(cur):
    cur.execute("DELETE FROM shopping_list")
    cur.execute("""
        SELECT name, unit, min_threshold, quantity
        FROM inventory
        WHERE quantity <= min_threshold
    """)
    low_items = cur.fetchall()
    for name, unit, min_th, qty in low_items:
        needed = max(min_th * 2 - qty, min_th)
        cur.execute(
            "INSERT OR REPLACE INTO shopping_list (name, needed_qty, unit) VALUES (?, ?, ?)",
            (name, round(needed, 2), unit),
        )


def get_inventory() -> List[Dict]:
    init_db()
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT name, quantity, unit, min_threshold, calories_per_unit FROM inventory ORDER BY name")
    rows = cur.fetchall()
    conn.close()
    return [
        {
            "name": r[0],
            "quantity": r[1],
            "unit": r[2],
            "min_threshold": r[3],
            "calories_per_unit": r[4],
        }
        for r in rows
    ]


def get_shopping_list() -> List[Dict]:
    init_db()
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT name, needed_qty, unit FROM shopping_list ORDER BY name")
    rows = cur.fetchall()
    conn.close()
    return [{"name": r[0], "needed_qty": r[1], "unit": r[2]} for r in rows]


def add_item(name: str, quantity: float, unit: str = "pcs", min_threshold: float = 1.0, calories_per_unit: float = 50.0) -> str:
    init_db()
    clean_name = name.strip().title()
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT quantity, unit FROM inventory WHERE LOWER(name) = LOWER(?)", (clean_name,))
    existing = cur.fetchone()
    if existing:
        new_qty = existing[0] + float(quantity)
        cur.execute("UPDATE inventory SET quantity = ? WHERE LOWER(name) = LOWER(?)", (new_qty, clean_name))
    else:
        cur.execute(
            "INSERT INTO inventory (name, quantity, unit, min_threshold, calories_per_unit) VALUES (?, ?, ?, ?, ?)",
            (clean_name, float(quantity), unit, float(min_threshold), float(calories_per_unit)),
        )
    _sync_shopping_list(cur)
    conn.commit()
    conn.close()
    return f"Added {quantity} {unit} of {clean_name}."


def use_item(name: str, quantity_used: float) -> str:
    init_db()
    clean_name = name.strip().title()
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT name, quantity, unit FROM inventory WHERE LOWER(name) = LOWER(?)", (clean_name,))
    row = cur.fetchone()
    if not row:
        conn.close()
        return f"{clean_name} was not found in inventory."

    actual_name, current_qty, unit = row
    used = float(quantity_used)
    if used > current_qty:
        conn.close()
        return f"Only {current_qty} {unit} of {actual_name} is available; cannot use {used} {unit}."

    new_qty = round(current_qty - used, 2)
    cur.execute("UPDATE inventory SET quantity = ? WHERE name = ?", (new_qty, actual_name))
    _sync_shopping_list(cur)
    conn.commit()
    conn.close()
    return f"Used {used} {unit} of {actual_name}. Remaining: {new_qty} {unit}."


def calculate_calories(items: List[Dict]) -> Dict:
    """items format: [{"name": "Paneer", "qty": 200}]"""
    inv = {item["name"].lower(): item for item in get_inventory()}
    total_kcal = 0.0
    breakdown = []
    for entry in items:
        n = entry.get("name", "").strip().lower()
        q = float(entry.get("qty", 0))
        kcal_per = inv[n]["calories_per_unit"] if n in inv else 50.0
        unit = inv[n]["unit"] if n in inv else "unit"
        sub = round(q * kcal_per, 1)
        total_kcal += sub
        breakdown.append(f"{entry.get('name')} ({q} {unit}): ~{sub} kcal")
    return {"total_calories": round(total_kcal, 1), "breakdown": breakdown}

