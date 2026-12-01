import sqlite3

import pandas as pd

import config

LINK_KEYS = {
    "ban": "account (BAN)",
    "email_address": "email",
    "handset_serial_num": "device IMEI",
    "shipping_address": "shipping address",
    "contact_number": "contact number",
    "driver_license": "driver licence",
}


def get_db() -> sqlite3.Connection:
    con = sqlite3.connect(config.DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def _clean(v):
    return None if v is None or (isinstance(v, float) and pd.isna(v)) or v == "" else v


def get_alarm(sales_id: str) -> dict | None:
    con = get_db()
    alarm = con.execute("SELECT * FROM alarms WHERE sales_id=?", (sales_id,)).fetchone()
    if alarm is None:
        return None
    order = con.execute("SELECT * FROM orders WHERE sales_id=?", (sales_id,)).fetchone()
    con.close()
    return {"alarm": dict(alarm), "order": dict(order) if order else None}


def decode_reason_codes(codes: str) -> list[dict]:
    con = get_db()
    out = []
    for code in (c.strip() for c in (codes or "").split("|") if c.strip()):
        row = con.execute("SELECT * FROM reason_codes WHERE code=?", (code,)).fetchone()
        out.append(dict(row) if row else {"code": code, "description": "unknown", "features": ""})
    con.close()
    return out


def describe_order(o: dict) -> str:
    """PII-free narrative of an order, used for embeddings and LLM evidence."""
    g = lambda k: _clean(o.get(k))
    ts = pd.to_datetime(g("order_timestamp"), errors="coerce", utc=True) if g("order_timestamp") else pd.NaT
    act = (
        pd.to_datetime(g("account_activation_timestamp"), errors="coerce", utc=True)
        if g("account_activation_timestamp")
        else pd.NaT
    )
    parts = [
        f"{g('ord_typ_cd') or 'unknown'} order, offer '{g('offer_desc') or 'n/a'}', "
        f"device {g('handset_model_prod') or 'n/a'}, catalogue price {g('catalogue_price') or 'n/a'}, brand {g('brand') or 'n/a'}"
    ]
    parts.append(f"channel {g('channel') or 'n/a'}, dealer {g('dealer_name') or 'n/a'}, credit class {g('credit_class') or 'n/a'}")
    if not pd.isna(ts):
        parts.append(f"ordered at hour {ts.hour} on {ts.day_name()}")
        if not pd.isna(act):
            parts.append(f"account age {(ts - act).days} days at order")
    email = g("email_address")
    if email and "@" in email:
        parts.append(f"email domain {email.split('@')[-1]}")
    elif not email:
        parts.append("email missing")
    parts.append("IMEI missing" if not g("handset_serial_num") else "IMEI present")
    sp, bp = g("shipping_postal_code"), g("billing_postal")
    if sp and bp:
        parts.append("shipping and billing postal codes " + ("match" if sp == bp else "differ"))
    return "; ".join(parts)


def link_analysis(order: dict, sales_id: str) -> list[dict]:
    """Other orders sharing identifiers with this order, and how many are fraud-labelled."""
    con = get_db()
    results = []
    for col, label in LINK_KEYS.items():
        v = _clean(order.get(col))
        if v is None:
            continue
        n, fraud, bans = con.execute(
            f"SELECT COUNT(*), COALESCE(SUM(is_fraud),0), COUNT(DISTINCT ban) FROM orders WHERE {col}=? AND sales_id<>?",
            (v, sales_id),
        ).fetchone()
        fraud_ids = [
            r[0]
            for r in con.execute(
                f"SELECT sales_id FROM orders WHERE {col}=? AND is_fraud=1 AND sales_id<>? LIMIT 5", (v, sales_id)
            )
        ]
        results.append(
            {"key": label, "other_orders": n, "fraud_labelled": fraud, "distinct_bans": bans, "fraud_sales_ids": fraud_ids}
        )
    dealer = _clean(order.get("dealer_name"))
    if dealer:
        n, fraud = con.execute(
            "SELECT COUNT(*), COALESCE(SUM(is_fraud),0) FROM orders WHERE dealer_name=?", (dealer,)
        ).fetchone()
        results.append({"key": f"dealer '{dealer}'", "other_orders": n, "fraud_labelled": fraud, "distinct_bans": None, "fraud_sales_ids": []})
    overall = con.execute("SELECT COUNT(*), SUM(is_fraud) FROM orders").fetchone()
    con.close()
    results.append({"key": "portfolio baseline", "other_orders": overall[0], "fraud_labelled": overall[1], "distinct_bans": None, "fraud_sales_ids": []})
    return results


def top_alarms(n: int = 10) -> list[dict]:
    con = get_db()
    rows = con.execute(
        "SELECT sales_id, ban, CONFIDENCE, CONFIDENCE_LABEL, REASON_CODE FROM alarms "
        "ORDER BY CAST(CONFIDENCE AS REAL) DESC LIMIT ?",
        (n,),
    ).fetchall()
    con.close()
    return [dict(r) for r in rows]
