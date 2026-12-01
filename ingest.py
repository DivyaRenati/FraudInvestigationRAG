"""Builds the SQLite store (orders, alarms, reason codes) and the Chroma collections (knowledge, cases)."""
import re
import sqlite3

import chromadb
import pandas as pd

import config
from tools import describe_order

ORDER_COLS = [
    "ban", "subscriber_no", "contact_number", "full_name", "order_timestamp", "account_activation_timestamp",
    "ord_typ_cd", "offer_desc", "brand", "handset_model_prod", "handset_serial_num", "catalogue_price",
    "shipping_address", "shipping_postal_code", "billing_postal", "billing_province", "email_address",
    "driver_license", "credit_class", "channel", "dealer_name", "dealer_city", "sub_frd", "ato_frd", "frd_date",
]
INDEXED = ["sales_id", "ban", "email_address", "handset_serial_num", "shipping_address", "contact_number", "driver_license", "dealer_name"]


def _norm_ids(df: pd.DataFrame, cols) -> None:
    for c in cols:
        df[c] = df[c].str.strip().str.replace(r"\.0$", "", regex=True)


def load_orders(con: sqlite3.Connection) -> None:
    want = set(ORDER_COLS) | {"sales_id", "catalogue_item_price"}
    con.execute("DROP TABLE IF EXISTS orders_raw")
    for f in config.ORDER_FILES:
        if not f.exists():
            print(f"  skip (missing): {f.name}")
            continue
        print(f"  loading {f.name}")
        for chunk in pd.read_csv(f, dtype=str, usecols=lambda c: c in want, chunksize=200_000, low_memory=False):
            chunk = chunk.rename(columns={"catalogue_item_price": "catalogue_price"})
            chunk = chunk.reindex(columns=["sales_id", *ORDER_COLS])
            _norm_ids(chunk, ["ban", "subscriber_no", "contact_number", "handset_serial_num"])
            chunk["email_address"] = chunk["email_address"].str.strip().str.lower()
            chunk["shipping_address"] = chunk["shipping_address"].str.strip().str.upper()
            chunk["is_fraud"] = (chunk["sub_frd"].notna() | chunk["ato_frd"].notna()).astype(int)
            chunk.dropna(subset=["sales_id"]).to_sql("orders_raw", con, if_exists="append", index=False)

    cols = ", ".join(["sales_id", *ORDER_COLS])
    con.execute("DROP TABLE IF EXISTS orders")
    # Bare columns come from the row holding MAX(is_fraud), so a fraud label wins over duplicates
    con.execute(f"CREATE TABLE orders AS SELECT {cols}, MAX(is_fraud) AS is_fraud FROM orders_raw GROUP BY sales_id")
    con.execute("DROP TABLE orders_raw")
    for c in INDEXED:
        con.execute(f"CREATE INDEX idx_orders_{c} ON orders({c})")
    con.commit()


def load_alarms_and_false_alarms(con: sqlite3.Connection) -> None:
    alarms = pd.read_csv(config.ALARMS_CSV, dtype=str)
    _norm_ids(alarms, ["ban", "subscriber_no"])
    alarms.to_sql("alarms", con, if_exists="replace", index=False)
    con.execute("CREATE INDEX IF NOT EXISTS idx_alarms_sales_id ON alarms(sales_id)")
    if config.FALSE_ALARM_CSV.exists():
        fp = pd.read_csv(config.FALSE_ALARM_CSV, dtype=str, usecols=["sales_id"]).drop_duplicates()
        fp.to_sql("false_alarms", con, if_exists="replace", index=False)
    con.commit()


def parse_reason_codes() -> dict[str, dict]:
    text = config.INFERENCE_PY.read_text(encoding="utf-8", errors="ignore")
    a, b, c = text.index("feature_friendly_map = {"), text.index("reason_code_map = {"), text.index("# Helper fuctions")
    pair = re.compile(r'"(\w+)"\s*:\s*"([^"]*)"')
    friendly, codes = dict(pair.findall(text[a:b])), dict(pair.findall(text[b:c]))
    feat_desc = {}
    if config.FEATURE_CSV.exists():
        fx = pd.read_csv(config.FEATURE_CSV)
        feat_desc = dict(zip(fx["Feature"], fx["Description"]))
    out: dict[str, dict] = {}
    for feat, rc in codes.items():
        r = out.setdefault(rc, {"names": [], "features": []})
        name = friendly.get(feat, feat)
        if name not in r["names"]:
            r["names"].append(name)
        r["features"].append(f"{feat} ({feat_desc.get(feat, 'no description')})")
    return {rc: {"description": " / ".join(v["names"]), "features": "; ".join(v["features"])} for rc, v in out.items()}


def build_knowledge(con: sqlite3.Connection, client) -> None:
    rcs = parse_reason_codes()
    con.execute("DROP TABLE IF EXISTS reason_codes")
    con.execute("CREATE TABLE reason_codes(code TEXT PRIMARY KEY, description TEXT, features TEXT)")
    con.executemany("INSERT INTO reason_codes VALUES (?,?,?)", [(k, v["description"], v["features"]) for k, v in rcs.items()])
    con.commit()

    ids, docs, metas = [], [], []
    for rc, v in rcs.items():
        ids.append(f"rc-{rc}")
        docs.append(f"Reason code {rc}: {v['description']}. Underlying model features: {v['features']}")
        metas.append({"type": "reason_code"})
    if config.PLAYBOOK.exists():
        for i, section in enumerate(s.strip() for s in config.PLAYBOOK.read_text(encoding="utf-8").split("---") if s.strip()):
            ids.append(f"playbook-{i}")
            docs.append(section)
            metas.append({"type": "playbook"})
    col = client.create_collection("knowledge")
    col.add(ids=ids, documents=docs, metadatas=metas)
    print(f"  knowledge docs: {len(ids)}")


def build_cases(con: sqlite3.Connection, client) -> None:
    fraud = con.execute(
        "SELECT * FROM orders WHERE is_fraud=1 ORDER BY RANDOM() LIMIT ?", (config.MAX_FRAUD_CASES,)
    ).fetchall()
    fps = []
    if con.execute("SELECT name FROM sqlite_master WHERE name='false_alarms'").fetchone():
        fps = con.execute("SELECT o.* FROM orders o JOIN false_alarms f ON o.sales_id=f.sales_id").fetchall()
    col = client.create_collection("cases")
    batch_ids, batch_docs, batch_meta = [], [], []
    seen = set()
    for outcome, rows in (("fraud", fraud), ("false_positive", fps)):
        for r in rows:
            r = dict(r)
            if r["sales_id"] in seen:
                continue
            seen.add(r["sales_id"])
            kind = "ato" if r.get("ato_frd") else "subscription"
            batch_ids.append(r["sales_id"])
            batch_docs.append(describe_order(r))
            batch_meta.append({"sales_id": r["sales_id"], "outcome": outcome, "fraud_type": kind if outcome == "fraud" else "none"})
            if len(batch_ids) == 500:
                col.add(ids=batch_ids, documents=batch_docs, metadatas=batch_meta)
                batch_ids, batch_docs, batch_meta = [], [], []
    if batch_ids:
        col.add(ids=batch_ids, documents=batch_docs, metadatas=batch_meta)
    print(f"  cases: {len(seen)} (fraud {len(fraud)}, false positive {len(fps)})")


def build() -> None:
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(config.DB_PATH)
    con.row_factory = sqlite3.Row
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    for name in ("knowledge", "cases"):
        try:
            client.delete_collection(name)
        except Exception:
            pass
    print("Orders")
    load_orders(con)
    print("Alarms")
    load_alarms_and_false_alarms(con)
    print("Knowledge")
    build_knowledge(con, client)
    print("Cases")
    build_cases(con, client)
    con.close()
    print("Done")
