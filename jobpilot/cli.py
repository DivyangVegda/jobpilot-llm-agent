"""CLI: seed data, simulate a day of churn, chat, or search."""
from __future__ import annotations

import argparse
import json

from .config import Settings
from .factory import build
from .synth import generate_jobs, simulate_day


def main(argv=None) -> None:
    p = argparse.ArgumentParser("jobpilot")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seed"); s.add_argument("--n", type=int, default=600)
    d = sub.add_parser("churn"); d.add_argument("--day", type=int, default=1)
    c = sub.add_parser("chat"); c.add_argument("--user", default="demo"); c.add_argument("--trace", action="store_true")
    q = sub.add_parser("search"); q.add_argument("query"); q.add_argument("-k", type=int, default=5)
    a = p.parse_args(argv)

    agent, service, store = build(Settings())
    if a.cmd == "seed":
        print("ingest:", store.upsert_jobs(generate_jobs(a.n)))
        print("index :", service.refresh())
    elif a.cmd == "churn":
        print("churn :", simulate_day(store, a.day))
        print("index :", service.refresh())
    elif a.cmd == "search":
        for r in service.search(a.query, k=a.k):
            print(f"{r.score:.3f} {r.job.id} {r.job.title} @ {r.job.company} | {r.job.location} {'(remote)' if r.job.remote else ''}")
    else:
        print("JobPilot - type a message (Ctrl-D to quit). Try: 'I know python and fastapi, 1 year experience, want remote LLM roles'")
        while True:
            try:
                msg = input("you> ").strip()
            except EOFError:
                break
            if msg:
                r = agent.chat(a.user, msg)
                print("bot>", r.text)
                if a.trace:
                    print(json.dumps(r.trace, indent=1))


if __name__ == "__main__":
    main()
