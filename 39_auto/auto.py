"""Automatic build-and-upload pipeline (runs in the background until the competition deadline).
User instruction (2026-11-05): use all 5 Kaggle uploads every day.
Loop:
  1. If Kaggle has an upload slot free and a built candidate is waiting -> validate it and submit it, then log
     its public score.
  2. Otherwise build the next candidate in queue.jsonl (training runs one at a time, so the CPU is never overloaded).
  3. Otherwise sleep and re-check (slots reset at 00:00 UTC = 5 AM PKT).
Every candidate is decided in advance and trained legitimately (CV only); the public score is only logged, never
used to choose or tune anything (competition rules forbid leaderboard probing).
queue.jsonl is re-read every loop, so new candidates can be appended while this runs.
State: state.json   Log: auto_log.txt
"""
import datetime as dt
import json
import os
import re
import subprocess
import time

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
COMP = "machine-learning-fall-26-challenge-1-iba-karachi"
DEADLINE = dt.datetime(2026, 11, 8, 18, 50, tzinfo=dt.timezone.utc)
# The Kaggle API token is read from a git-ignored .env file in the repo root (line: Kaggle_token=...). Never hard-code it.
TOKEN = [l.split("=", 1)[1].strip() for l in open(f"{ROOT}/.env") if l.startswith("Kaggle_token")][0]
ENV = dict(os.environ, KAGGLE_API_TOKEN=TOKEN)
KAGGLE = f"{ROOT}/.venv/bin/kaggle"
STATE_F, LOG_F, QUEUE_F = f"{HERE}/state.json", f"{HERE}/auto_log.txt", f"{HERE}/queue.jsonl"


def log(msg):
    line = f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M:%S} UTC | {msg}"
    print(line, flush=True)
    open(LOG_F, "a").write(line + "\n")


def load_state():
    return json.load(open(STATE_F)) if os.path.exists(STATE_F) else {}


def save_state(s):
    json.dump(s, open(STATE_F, "w"), indent=2)


def queue():
    return [json.loads(l) for l in open(QUEUE_F) if l.strip() and not l.startswith("#")]


def remaining_slots():
    try:
        out = subprocess.run([KAGGLE, "competitions", "submission-limits", COMP], env=ENV, capture_output=True,
                             text=True, timeout=120).stdout
        m = re.search(r"Remaining today:\s*(\d+)", out)
        return int(m.group(1)) if m else 0
    except Exception as e:  # network hiccup -> treat as no slot, retry later
        log(f"limit check failed: {e}")
        return 0


def valid(path):
    # Guard against uploading a malformed file (a bad upload still burns one of the daily slots)
    s, t = pd.read_csv(path), pd.read_csv(f"{ROOT}/data/test.csv")
    return (len(s) == len(t) and list(s.columns) == ["encounter_id", "readmit_30d"]
            and set(s.encounter_id) == set(t.encounter_id) and s.readmit_30d.notna().all()
            and s.readmit_30d.between(0, 1).all())


def cv_of(item):
    p = os.path.join(ROOT, os.path.dirname(item["file"]), "results.json")
    try:
        return json.load(open(p)).get("cv_auc")
    except Exception:
        return None


def submit(item, st):
    path = os.path.join(ROOT, item["file"])
    cv = cv_of(item)
    msg = f"auto {item['name']} | {item['desc']}" + (f" | CV {cv}" if cv else "")
    out = subprocess.run([KAGGLE, "competitions", "submit", COMP, "-f", path, "-m", msg[:240]], env=ENV,
                         capture_output=True, text=True, timeout=600)
    ref = re.search(r"Submission ref:\s*(\d+)", out.stdout + out.stderr)
    if not ref:
        log(f"SUBMIT FAILED {item['name']}: {(out.stdout + out.stderr)[-300:]}")
        st[item["name"]]["fails"] = st[item["name"]].get("fails", 0) + 1
        if st[item["name"]]["fails"] >= 3:
            st[item["name"]]["status"] = "failed"
        return
    st[item["name"]].update(status="submitted", ref=ref.group(1), cv=cv,
                            submitted_at=f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M} UTC")
    save_state(st)
    time.sleep(90)  # give Kaggle time to score the submission before reading the public score back
    try:
        csv = subprocess.run([KAGGLE, "competitions", "submissions", COMP, "--format", "csv"], env=ENV,
                             capture_output=True, text=True, timeout=120).stdout
        row = [l for l in csv.splitlines() if l.startswith(ref.group(1))][0]
        st[item["name"]]["public"] = re.findall(r"0\.\d{4,6}", row)[-1]
    except Exception:
        st[item["name"]]["public"] = "pending"
    log(f"UPLOADED {item['name']} ref={ref.group(1)} CV={cv} public={st[item['name']].get('public')}")


def build(item, st):
    log(f"BUILD start {item['name']}")
    for cmd in item.get("build", []):
        r = subprocess.run(cmd, shell=True, cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0:
            log(f"BUILD FAILED {item['name']} at `{cmd}`: {(r.stdout + r.stderr)[-400:]}")
            st[item["name"]]["status"] = "failed"
            return
    path = os.path.join(ROOT, item["file"])
    if os.path.exists(path) and valid(path):
        st[item["name"]]["status"] = "built"
        log(f"BUILD ok {item['name']} CV={cv_of(item)}")
    else:
        st[item["name"]]["status"] = "failed"
        log(f"BUILD produced no valid file for {item['name']}")


if __name__ == "__main__":
    log("auto pipeline started")
    while dt.datetime.now(dt.timezone.utc) < DEADLINE:
        st, q = load_state(), queue()
        for it in q:
            st.setdefault(it["name"], {"status": "pending"})
        save_state(st)
        built = [it for it in q if st[it["name"]]["status"] == "built"]
        if built and remaining_slots() > 0:
            submit(built[0], st)
            save_state(st)
            continue
        todo = [it for it in q if st[it["name"]]["status"] == "pending"]
        if todo:
            build(todo[0], st)
            save_state(st)
            continue
        time.sleep(600)
    log("deadline reached, pipeline stopped")
