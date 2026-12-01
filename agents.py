"""Multi-agent fraud alarm investigation: three evidence analysts, a lead investigator and a critic."""
from concurrent.futures import ThreadPoolExecutor

import chromadb

import config
import llm
import tools

_client = None


def _collection(name: str):
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    return _client.get_collection(name)


def _reason(system: str, evidence: str) -> str:
    return llm.chat(system, evidence) if llm.available() else evidence


GROUNDING = (
    "Use ONLY the evidence provided; never invent facts. Be concise (max 150 words). "
    "Cite evidence with its bracket tag, e.g. [RC14] or [LINK:email]."
)


def alarm_analyst(case: dict) -> str:
    """Explains why the model raised the alarm, grounded in reason codes and retrieved knowledge."""
    alarm, order = case["alarm"], case["order"] or {}
    codes = tools.decode_reason_codes(alarm["REASON_CODE"])
    code_txt = "\n".join(f"[{c['code']}] {c['description']} (features: {c['features']})" for c in codes)
    hits = _collection("knowledge").query(
        query_texts=[f"{alarm['POSSIBLE_REASON']} {tools.describe_order(order)}"], n_results=4
    )["documents"][0]
    evidence = (
        f"Alarm: score {alarm['PREDICTION_SCORE']}, confidence {alarm['CONFIDENCE']} ({alarm['CONFIDENCE_LABEL']})\n"
        f"Order facts: {tools.describe_order(order) if order else 'order details not found'}\n"
        f"Reason codes:\n{code_txt}\nRelevant knowledge:\n" + "\n".join(f"- {h}" for h in hits)
    )
    return _reason(f"You are an alarm analyst. Explain why this fraud alarm fired and which drivers are most meaningful. {GROUNDING}", evidence)


def link_analyst(case: dict) -> str:
    """Finds other orders sharing identifiers and their fraud labels."""
    if not case["order"]:
        return "No order details available, link analysis skipped."
    links = tools.link_analysis(case["order"], case["alarm"]["sales_id"])
    evidence = "\n".join(
        f"[LINK:{r['key']}] other orders={r['other_orders']}, fraud-labelled={r['fraud_labelled']}, "
        f"distinct BANs={r['distinct_bans']}, fraud sales_ids={r['fraud_sales_ids']}"
        for r in links
    )
    return _reason(
        "You are a link analyst. Judge whether shared identifiers indicate a fraud ring or a legitimate pattern. "
        "Compare dealer fraud rate with the portfolio baseline. Labels lag order date, so unlabelled recent orders are not proof of legitimacy. "
        + GROUNDING,
        evidence,
    )


def precedent_analyst(case: dict) -> str:
    """Retrieves similar past cases (fraud vs false positive) and summarises their outcomes."""
    if not case["order"]:
        return "No order details available, precedent search skipped."
    sid = case["alarm"]["sales_id"]
    res = _collection("cases").query(
        query_texts=[tools.describe_order(case["order"])], n_results=10, where={"sales_id": {"$ne": sid}}
    )
    lines, fraud = [], 0
    for i, (doc, meta) in enumerate(zip(res["documents"][0], res["metadatas"][0]), 1):
        fraud += meta["outcome"] == "fraud"
        lines.append(f"[CASE{i}] outcome={meta['outcome']} type={meta['fraud_type']}: {doc}")
    evidence = f"{fraud} of {len(lines)} most similar past cases were confirmed fraud.\n" + "\n".join(lines)
    return _reason(
        "You are a precedent analyst. Summarise what similar historical cases suggest, noting that the case base over-represents "
        "fraud so the fraud ratio is biased upward. " + GROUNDING,
        evidence,
    )


def lead_investigator(case: dict, findings: dict[str, str]) -> str:
    body = "\n\n".join(f"## {k}\n{v}" for k, v in findings.items())
    if not llm.available():
        return body
    return llm.chat(
        "You are the lead fraud investigator. Combine the analyst findings into a report with sections: "
        "Verdict (TRUE_POSITIVE_LIKELY, FALSE_POSITIVE_LIKELY or NEEDS_MANUAL_REVIEW), Confidence (low/medium/high), "
        "Key evidence, Counter-evidence, Recommended actions. Do not add facts beyond the findings.",
        f"Sales ID: {case['alarm']['sales_id']}\n{body}",
    )


def critic(report: str, findings: dict[str, str]) -> str:
    if not llm.available():
        return report
    body = "\n\n".join(f"## {k}\n{v}" for k, v in findings.items())
    return llm.chat(
        "You are a critic. Check the report against the analyst findings. Remove or correct any claim not supported by the findings, "
        "and make sure the verdict is consistent with the evidence. Return the corrected final report in the same format, "
        "then a one-line 'Review notes:' listing what you changed (or 'none').",
        f"FINDINGS:\n{body}\n\nREPORT:\n{report}",
    )


def investigate(sales_id: str) -> str:
    case = tools.get_alarm(sales_id)
    if case is None:
        return f"No alarm found for sales_id {sales_id}"
    analysts = {"Alarm analysis": alarm_analyst, "Link analysis": link_analyst, "Precedent analysis": precedent_analyst}
    with ThreadPoolExecutor(max_workers=len(analysts)) as pool:
        futures = {name: pool.submit(fn, case) for name, fn in analysts.items()}
        findings = {name: f.result() for name, f in futures.items()}
    return critic(lead_investigator(case, findings), findings)
