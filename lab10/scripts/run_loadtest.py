"""Start the service, run Locust with 1, 10, 50, 100 users and save p50/p95/p99.
Run from lab10/ :  python scripts/run_loadtest.py"""
import csv
import os
import platform
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

LAB10 = Path(__file__).resolve().parent.parent
RES = LAB10 / "results"
URL = "http://127.0.0.1:8000"
SECONDS = 30

env = dict(os.environ, REQUEST_LOG=str(LAB10 / "logs" / "loadtest_requests.jsonl"))
server = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", "8000", "--log-level", "warning"],
                          cwd=LAB10, env=env)
try:
    for _ in range(100):
        try:
            urllib.request.urlopen(URL + "/health", timeout=1)
            break
        except OSError:
            time.sleep(0.2)
    else:
        sys.exit("server did not start")
    rows = []
    for users in [1, 10, 50, 100]:
        prefix = RES / f"locust_{users}"
        subprocess.run([sys.executable, "-m", "locust", "-f", str(LAB10 / "scripts" / "locustfile.py"), "--headless",
                        "-u", str(users), "-r", str(users), "-t", f"{SECONDS}s", "--host", URL, "--csv", str(prefix),
                        "--only-summary"], check=False, capture_output=True)
        total = [r for r in csv.DictReader(open(f"{prefix}_stats.csv")) if r["Name"] == "Aggregated"][0]
        rows.append([users, total["Request Count"], total["Failure Count"], f"{float(total['Requests/s']):.1f}",
                     total["50%"], total["95%"], total["99%"]])
        print(rows[-1])
finally:
    server.terminate()

head = ["users", "requests", "failures", "requests/s", "p50 ms", "p95 ms", "p99 ms"]
with open(RES / "loadtest.csv", "w", newline="") as f:
    csv.writer(f).writerows([head] + rows)
table = ["| " + " | ".join(head) + " |", "|" + "---:|" * len(head)]
table += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
note = f"{SECONDS} s per level, 1 uvicorn worker, client and server on the same machine ({platform.platform()})."
(RES / "loadtest.md").write_text("\n".join(table) + "\n\n" + note + "\n", encoding="utf-8")
