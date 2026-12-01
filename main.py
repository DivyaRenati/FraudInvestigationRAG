import argparse


def main() -> None:
    p = argparse.ArgumentParser(description="Fraud alarm investigation (multi-agent RAG)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="Build SQLite store and vector indexes")
    ls = sub.add_parser("list", help="List highest-confidence alarms")
    ls.add_argument("-n", type=int, default=10)
    inv = sub.add_parser("investigate", help="Investigate one alarm")
    inv.add_argument("sales_id")
    args = p.parse_args()

    if args.cmd == "build":
        import ingest
        ingest.build()
    elif args.cmd == "list":
        import tools
        for r in tools.top_alarms(args.n):
            print(f"{r['sales_id']}  conf={r['CONFIDENCE']}  {r['CONFIDENCE_LABEL']}  {r['REASON_CODE']}")
    else:
        import agents
        print(agents.investigate(args.sales_id))


if __name__ == "__main__":
    main()
