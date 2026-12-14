#!/usr/bin/env python3
"""Capture portfolio screenshots from the local dashboard via Chrome CDP."""
from __future__ import annotations

import base64
import json
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

from websockets.sync.client import connect

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PORT = 9224
PROFILE = Path("/tmp/mmlab_chrome_shot")
OUT = Path("docs/assets")
OUT.mkdir(parents=True, exist_ok=True)
URL = "http://127.0.0.1:8502"

shutil.rmtree(PROFILE, ignore_errors=True)
proc = subprocess.Popen([
    CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
    f"--remote-debugging-port={PORT}", f"--user-data-dir={PROFILE}",
    "--window-size=1600,1250", "--force-device-scale-factor=1", "about:blank",
], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

try:
    for _ in range(40):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json/version", timeout=1)
            break
        except Exception:
            time.sleep(0.25)

    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/json/new?{URL}", method="PUT")
    with urllib.request.urlopen(req, timeout=5) as r:
        target = json.load(r)
    ws = connect(target["webSocketDebuggerUrl"], max_size=50_000_000, legacy=True)
    msg_id = [0]

    def call(method: str, params: dict | None = None):
        msg_id[0] += 1
        ws.send(json.dumps({"id": msg_id[0], "method": method, "params": params or {}}))
        while True:
            raw = json.loads(ws.recv())
            if raw.get("id") == msg_id[0]:
                if "error" in raw:
                    raise RuntimeError(raw["error"])
                return raw.get("result", {})

    def evaluate(script: str):
        return call("Runtime.evaluate", {"expression": script, "awaitPromise": True,
                                         "returnByValue": True}).get("result", {}).get("value")

    call("Page.enable")
    call("Runtime.enable")
    time.sleep(9)

    def wait_ready(timeout: float = 40.0) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            busy = evaluate(
                "(() => document.querySelector('[data-testid=\"stStatusWidget\"]') ? 1 : "
                "document.querySelectorAll('[data-stale=\"true\"]').length)()")
            if not busy:
                evaluate("window.scrollTo(0,0); 'ok'")
                time.sleep(1.0)
                return True
            time.sleep(0.5)
        return False

    def shot(name: str) -> None:
        ready = wait_ready()
        data = call("Page.captureScreenshot", {"format": "png", "fromSurface": True,
                                               "captureBeyondViewport": False})["data"]
        (OUT / name).write_bytes(base64.b64decode(data))
        print(("ready" if ready else "TIMEOUT"), "wrote", OUT / name,
              (OUT / name).stat().st_size)

    shot("01_overview.png")

    pages = [
        ("Exchange Simulator", "02_exchange_simulator.png"),
        ("Market Making Lab", "03_market_making_lab.png"),
        ("Stochastic Control", "04_stochastic_control.png"),
        ("Optimal Execution", "05_optimal_execution.png"),
        ("Hawkes Lab", "06_hawkes_lab.png"),
        ("Risk Lab", "07_risk_lab.png"),
        ("Strategy Comparison", "08_strategy_comparison.png"),
        ("Research Reports", "09_research_reports.png"),
    ]
    for label, name in pages:
        ok = evaluate(
            "(() => {const el=[...document.querySelectorAll('[data-testid=\"stSidebar\"] a')]"
            f".find(e=>e.innerText.trim()==={json.dumps(label)}); if(!el) return false;"
            "el.click(); window.scrollTo(0,0); return true;})()")
        if not ok:
            print("page not found:", label)
            continue
        time.sleep(3.0)
        shot(name)

    ws.close()
finally:
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()
