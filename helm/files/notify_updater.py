#!/usr/bin/env python3
"""
notify_updater.py — Slack alerting and daily digest for the ELog index updater.

Two modes, one script, both run as CronJobs beside the updater:

  --mode alert    Runs a few minutes after every updater run. Posts NOTHING
                  when the run was clean. Slack only lights up when a human
                  has to do something.
  --mode digest   Runs once a day. Always posts a short summary: how many
                  entries were indexed since the last digest, how far the
                  index has got, and whether anything is still stuck.

Everything it knows comes off the updater's state volume — the checkpoint and
the per-run logs that run_update.py writes there. It deliberately does not
talk to the Kubernetes API: that would need a Role and RoleBinding, which are
not grantable at this access level, and the volume turns out to carry the
information that matters anyway. A Job that exits 0 having dropped real
entries looks perfect from the API; the log is the only place that is written
down.

What this costs: a suspended CronJob cannot be seen directly. It surfaces as
staleness once STALE_HOURS passes with no completed run, which is the same
alert, later.

Dependencies: the standard library only.

Environment (set by the chart, see values.yaml `notify:`):
  SLACK_WEBHOOK_URL   required unless --dry-run
  ELOG_STATE_DIR      the updater's state volume          (default /state)
  COLLECTION_NAME     selects the checkpoint and the logs (required)
  UPDATER_CRONJOB     name used in the "how to look" hint (display only)
  STALE_HOURS         age of last success that alerts     (default 10)
  KNOWN_BAD_IDS       IDs that fail every run, not news   (default empty)
  REPEAT_HOURS        re-send an unchanged alert this often (default 24)
  IN_FLIGHT_MINUTES   a log still being written this recently means a run is
                      in progress, so say nothing yet     (default 15)
  DISPLAY_TZ          timezone for human-readable times   (default America/Chicago)

Exit status: 0 when the check ran, 1 when it could not (Slack rejected the
post, the state volume is unreadable). A non-zero exit makes the notify Job
itself go red, so a broken alarm is visible rather than silently never firing.
"""

import argparse
import glob
import json
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

STATE_DIR = os.environ.get("ELOG_STATE_DIR", "/state")
NOTIFY_STATE = os.path.join(STATE_DIR, "notify_state.json")


# ── small helpers ────────────────────────────────────────────────────────────

def env_int(name, default):
    try:
        return int(os.environ.get(name, "").strip())
    except ValueError:
        return default


def parse_stamp(value):
    """'2026-12-16T05:00:28Z' -> aware datetime, or None."""
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def fmt_stamp(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def local(dt):
    """Render a UTC datetime in DISPLAY_TZ, falling back to UTC.

    python:3.11-slim does not always ship the tz database, and a missing
    timezone must not take the alarm down — a summary with the wrong clock is
    far better than no summary.
    """
    if dt is None:
        return "never"
    try:
        from zoneinfo import ZoneInfo
        return dt.astimezone(ZoneInfo(os.environ.get("DISPLAY_TZ", "America/Chicago"))) \
                 .strftime("%a %d %b %H:%M %Z")
    except Exception:
        return dt.strftime("%a %d %b %H:%M UTC")


def human_age(dt, now):
    if dt is None:
        return "never"
    mins = int((now - dt).total_seconds() // 60)
    if mins < 60:
        return f"{mins}m ago"
    if mins < 60 * 48:
        return f"{mins // 60}h ago"
    return f"{mins // 1440}d ago"


# ── reading the state volume ─────────────────────────────────────────────────

def read_checkpoint(collection):
    path = os.path.join(STATE_DIR, f"init_checkpoint_{collection}.json")
    try:
        with open(path) as f:
            return json.load(f)
    except OSError:
        return None
    except json.JSONDecodeError as e:
        # Worth alerting on in its own right: the updater refuses to start
        # against an unreadable checkpoint.
        return {"_corrupt": str(e)}


# The lines run_update.py ends a normal run with.
RE_DONE = re.compile(r"Done\.\s+Stored:\s*(\d+)\s*\|\s*Skipped:\s*(\d+)\s*\|"
                     r"\s*Dropped:\s*(\d+)\s*\|\s*Max ID:\s*(\d+)")
RE_THISRUN = re.compile(r"This run: absent=(\d+).*?failed=(\d+)")
RE_PARKED = re.compile(r"recorded in the checkpoint for retry on the next run:\s*\[([^\]]*)\]")
# A run with no new IDs to walk returns early (run_update.py:1012) and never
# prints a Done line. That is a successful run, not a truncated one — on an
# 8-hourly schedule a quiet overnight window hits this regularly — so it must
# not be read as "the process died halfway".
RE_NOOP = re.compile(r"Checkpoint already at max ID")
# Marks the log as belonging to a normal update run at all. --repair,
# --recount and --reconcile write a log under the same name pattern and
# legitimately never print a Done line; reading one of those as "the scheduled
# run died halfway" would be a false alarm raised by someone following the
# runbook. Classify by content, which is what actually distinguishes them.
RE_IS_UPDATE_RUN = re.compile(r"Processing IDs|Done\.\s+Stored:|Checkpoint already at max ID")
# First timestamp in the file, for the run's duration.
RE_FIRST_TS = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", re.MULTILINE)


def read_runs(collection):
    """Every normal update run on the volume, oldest first.

    Each entry: path, mtime (when the run last wrote), started, complete,
    plus whatever the run reported. Repair/recount/reconcile logs are left
    out entirely — they are not runs of the thing being watched.
    """
    runs = []
    pattern = os.path.join(STATE_DIR, "logs", f"update_{collection}_*.log")
    for path in glob.glob(pattern):
        try:
            mtime = datetime.fromtimestamp(os.path.getmtime(path), timezone.utc)
            with open(path, errors="replace") as f:
                text = f.read()
        except OSError:
            continue
        if not RE_IS_UPDATE_RUN.search(text):
            continue

        def last(rx):
            found = list(rx.finditer(text))
            return found[-1] if found else None

        run = {"path": path, "name": os.path.basename(path), "mtime": mtime,
               "complete": False, "noop": False, "parked": []}

        m = RE_FIRST_TS.search(text)
        if m:
            try:
                run["started"] = datetime.strptime(
                    m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            except ValueError:
                pass

        m = last(RE_DONE)
        if m:
            run.update(complete=True, stored=int(m.group(1)), skipped=int(m.group(2)),
                       dropped=int(m.group(3)), max_id=int(m.group(4)))
        elif RE_NOOP.search(text):
            run.update(complete=True, noop=True)

        m = last(RE_THISRUN)
        if m:
            run.update(absent=int(m.group(1)), failed=int(m.group(2)))
        m = last(RE_PARKED)
        if m:
            run["parked"] = [int(x) for x in re.findall(r"\d+", m.group(1))]
        runs.append(run)

    runs.sort(key=lambda r: r["mtime"])
    return runs


# ── notify state (dedup + digest baseline), on the same volume ───────────────

def load_notify_state():
    try:
        with open(NOTIFY_STATE) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def save_notify_state(state):
    """Atomic: a half-written state file would be read as 'no baseline' and
    silently reset the digest's counting."""
    tmp = NOTIFY_STATE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2, sort_keys=True)
    os.replace(tmp, NOTIFY_STATE)


# ── gather ───────────────────────────────────────────────────────────────────

def collect(collection, now, in_flight_minutes):
    runs = read_runs(collection)
    last_run = runs[-1] if runs else None
    completed = [r for r in runs if r["complete"]]
    last_success = completed[-1]["mtime"] if completed else None

    # Trailing runs that never completed, newest first. A run that died before
    # opening its log leaves nothing here at all; that case shows up as
    # staleness instead, which is the same alert one cycle later.
    consecutive_failures = 0
    for r in reversed(runs):
        if r["complete"]:
            break
        consecutive_failures += 1

    # An incomplete log still being appended to means the run is in progress.
    in_flight = bool(last_run
                     and not last_run["complete"]
                     and now - last_run["mtime"] < timedelta(minutes=in_flight_minutes))

    return {
        "runs": runs,
        "last_run": last_run,
        "last_success": last_success,
        "consecutive_failures": consecutive_failures,
        "in_flight": in_flight,
        "checkpoint": read_checkpoint(collection),
        "cronjob": os.environ.get("UPDATER_CRONJOB", "elog-search-updater"),
        "now": now,
    }


# ── judge ────────────────────────────────────────────────────────────────────

def problems(facts, stale_hours, known_bad):
    """Return [{level, title, detail, key}], worst first. Empty means quiet."""
    out = []
    run = facts["last_run"]
    hint = (f"`oc debug cronjob/{facts['cronjob']}` then "
            f"`tail -c 4000 /state/logs/{run['name']}`" if run else
            f"`oc debug cronjob/{facts['cronjob']}` then `ls /state/logs/`")

    if not facts["runs"]:
        out.append(dict(level="CRITICAL", key="no-runs",
                        title="No updater run logs on the state volume",
                        detail="run_update.py writes one per run and none exist. Either it "
                               "has never run, or it is not writing to this volume."))
        return out

    last_ok = facts["last_success"]
    age_h = None if last_ok is None else (facts["now"] - last_ok).total_seconds() / 3600
    if last_ok is None:
        out.append(dict(level="CRITICAL", key="never-succeeded",
                        title="No updater run has ever completed",
                        detail=f"{len(facts['runs'])} run(s) logged, none reached the end. {hint}"))
    elif age_h > stale_hours:
        out.append(dict(level="CRITICAL", key="stale",
                        title=f"No completed updater run for {int(age_h)}h",
                        detail=f"Threshold is {stale_hours}h, last completion {local(last_ok)}. "
                               f"Runs are scheduled every 8h, so this is at least two missed. "
                               f"A suspended CronJob also looks like this — check "
                               f"`oc get cronjob {facts['cronjob']}` first."))

    n_fail = facts["consecutive_failures"]
    if n_fail >= 2:
        out.append(dict(level="CRITICAL", key="runs-failed",
                        title=f"{n_fail} updater runs in a row stopped before finishing",
                        detail=f"A single one is left alone because the next run recovers from "
                               f"the checkpoint. Two means it is not recovering — an OOM kill, "
                               f"Qdrant unreachable or a rotated ECL password all look like "
                               f"this. {hint}"))
    elif n_fail == 1:
        # Deliberately not an alert. The next run walks from the checkpoint and
        # picks up whatever this one missed, so there is nothing for a human to
        # do yet. It goes in the morning digest, and if the next run fails too
        # the branch above fires — by which point `stale` has usually fired
        # anyway, since two missed 8-hourly runs puts the last completion past
        # staleHours.
        pass

    if run["complete"]:
        if run.get("failed", 0) > 0:
            out.append(dict(level="CRITICAL", key="failed-entries",
                            title=f"{run['failed']} real entr(ies) were not ingested",
                            detail="These exist in ECL but are missing from the index. They are "
                                   "parked in the checkpoint and retried next run; if that does "
                                   "not clear them, they need a look."))
        new_bad = sorted(set(run["parked"]) - known_bad)
        if new_bad:
            shown = ", ".join(str(i) for i in new_bad[:10])
            more = f" (+{len(new_bad) - 10} more)" if len(new_bad) > 10 else ""
            out.append(dict(level="WARNING", key="new-bad:" + ",".join(map(str, new_bad)),
                            title=f"{len(new_bad)} new ID(s) will not parse",
                            detail=f"IDs {shown}{more}. These are new — the known-bad set "
                                   f"({', '.join(map(str, sorted(known_bad))) or 'empty'}) is "
                                   "already accounted for. Likely more malformed XML from ECL; "
                                   "worth adding to the open ticket."))

    cp = facts["checkpoint"]
    if cp is None:
        out.append(dict(level="CRITICAL", key="no-checkpoint",
                        title="No checkpoint file on the state volume",
                        detail="The next run would re-walk every ID from 1."))
    elif "_corrupt" in cp:
        out.append(dict(level="CRITICAL", key="checkpoint-corrupt",
                        title="The checkpoint file is not valid JSON",
                        detail=f"{cp['_corrupt']}. Do NOT --reset: inspect it by hand, or a "
                               "full re-walk of every ID follows."))

    order = {"CRITICAL": 0, "WARNING": 1}
    out.sort(key=lambda p: order.get(p["level"], 2))
    return out


# ── Slack ────────────────────────────────────────────────────────────────────

def slack_post(payload, dry_run):
    if dry_run:
        print(json.dumps(payload, indent=2))
        return
    url = os.environ.get("SLACK_WEBHOOK_URL", "").strip()
    if not url:
        raise RuntimeError("SLACK_WEBHOOK_URL is empty — nowhere to post.")
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            body = r.read().decode(errors="replace").strip()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Slack rejected the post: HTTP {e.code} "
                           f"{e.read().decode(errors='replace').strip()}") from e
    if body != "ok":
        raise RuntimeError(f"Slack replied {body!r} instead of 'ok'.")


def section(text):
    return {"text": text,
            "blocks": [{"type": "section", "text": {"type": "mrkdwn", "text": text}}]}


# ── modes ────────────────────────────────────────────────────────────────────

def run_alert(facts, stale_hours, known_bad, repeat_hours, dry_run):
    # A run still writing its log is not a problem, and half-written state
    # would read like one. Say nothing; the next tick judges the finished run.
    if facts["in_flight"]:
        print("A run is in flight; nothing to judge yet.")
        return 0

    found = problems(facts, stale_hours, known_bad)
    if not found:
        print("Clean run — staying quiet.")
        state = load_notify_state()
        if state.pop("last_alert", None) is not None:
            # Clear the dedup record so a recurrence posts immediately rather
            # than being suppressed as "same as last time".
            save_notify_state(state)
        return 0

    signature = "|".join(f"{p['level']}:{p['key']}" for p in found)
    state = load_notify_state()
    prev = state.get("last_alert") or {}
    prev_ts = parse_stamp(prev.get("ts"))
    if (prev.get("signature") == signature and prev_ts is not None
            and facts["now"] - prev_ts < timedelta(hours=repeat_hours)):
        print(f"Same problem as {prev['ts']}, inside the {repeat_hours}h repeat "
              "window — not re-posting.")
        return 0

    worst = found[0]["level"]
    icon = ":rotating_light:" if worst == "CRITICAL" else ":warning:"
    lines = [f"{icon} *ELog index updater — {worst.lower()}*"]
    for p in found:
        lines.append(f"\n*{p['title']}*\n{p['detail']}")

    run = facts["last_run"]
    if run and run["complete"] and not run.get("noop"):
        lines.append(f"\n_Last completed run indexed up to ECL ID {run.get('max_id', '?')} · "
                     f"{run.get('stored', '?')} entries in the index._")
    lines.append(f"_Last completed run {human_age(facts['last_success'], facts['now'])}"
                 + (f" · log `{run['name']}`_" if run else "_"))

    slack_post(section("\n".join(lines)), dry_run)
    if not dry_run:
        state["last_alert"] = {"signature": signature, "ts": fmt_stamp(facts["now"])}
        save_notify_state(state)
    print(f"Posted a {worst} alert with {len(found)} problem(s).")
    return 0


def run_digest(facts, known_bad, dry_run):
    cp = facts["checkpoint"] or {}
    run = facts["last_run"] or {}
    stored = cp.get("stored", run.get("stored"))
    skipped = cp.get("skipped", run.get("skipped"))
    last_id = cp.get("last_id", run.get("max_id"))

    state = load_notify_state()
    prev = state.get("last_digest") or {}
    prev_ts = parse_stamp(prev.get("ts"))

    lines = [":newspaper: *ELog index — daily summary*"]

    if prev and stored is not None and prev.get("stored") is not None:
        d_stored = stored - prev["stored"]
        d_skipped = (skipped or 0) - (prev.get("skipped") or 0)
        d_ids = (last_id or 0) - (prev.get("last_id") or 0)
        since = f"since {local(prev_ts)}" if prev_ts else "since the last summary"
        lines.append(f"*{d_stored} new entries indexed* {since} "
                     f"({d_ids} ECL IDs walked, {d_skipped} skipped as not worth indexing).")
    else:
        lines.append("First summary — recording a baseline, so counts start tomorrow.")

    lines.append(f"Index now holds *{stored if stored is not None else '?'}* entries, "
                 f"current to ECL ID *{last_id if last_id is not None else '?'}*.")

    ok = facts["last_success"]
    last_complete = next((r for r in reversed(facts["runs"]) if r["complete"]), None)
    if last_complete and last_complete.get("started"):
        secs = int((last_complete["mtime"] - last_complete["started"]).total_seconds())
        lines.append(f"Last completed run {local(ok)}, took {secs}s.")
    else:
        lines.append(f"Last completed run {human_age(ok, facts['now'])}.")

    # A run that stopped short and was recovered by the next one never alerted,
    # by design. It still belongs here: silence about it would mean nobody ever
    # learns the updater is failing intermittently.
    failed_since = [r["name"] for r in facts["runs"]
                    if not r["complete"] and (prev_ts is None or r["mtime"] > prev_ts)]
    if failed_since and facts["consecutive_failures"] >= 2:
        lines.append(f":rotating_light: {len(failed_since)} run(s) stopped short and it is "
                     "still failing — alerted separately.")
    elif failed_since:
        lines.append(f"_{len(failed_since)} run(s) stopped before finishing since the last "
                     f"summary ({', '.join(failed_since[-2:])}); the next run recovered from "
                     "the checkpoint, so nothing was lost._")

    parked = set(run.get("parked") or [])
    new_bad = sorted(parked - known_bad)
    if new_bad:
        lines.append(f":warning: {len(new_bad)} new unparseable ID(s): "
                     f"{', '.join(map(str, new_bad[:10]))} — alerted separately.")
    elif parked:
        lines.append(f"_{len(parked)} known-bad ID(s) still unparseable "
                     f"({', '.join(map(str, sorted(parked)))}) — ECL-side XML, "
                     "retried every run._")

    slack_post(section("\n".join(lines)), dry_run)
    if not dry_run:
        state["last_digest"] = {"ts": fmt_stamp(facts["now"]), "stored": stored,
                                "skipped": skipped, "last_id": last_id}
        save_notify_state(state)
    print("Posted the daily summary.")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["alert", "digest"], required=True)
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the Slack payload instead of posting it, and leave the "
                         "dedup/baseline state untouched.")
    args = ap.parse_args()

    collection = os.environ.get("COLLECTION_NAME")
    if not collection:
        sys.exit("COLLECTION_NAME must be set.")
    if not os.path.isdir(STATE_DIR):
        # Tell Slack the watchdog itself is blind, then fail the Job. Silence
        # is the one outcome to avoid.
        try:
            slack_post(section(
                ":rotating_light: *ELog index updater — the alarm cannot see the state volume*\n"
                f"`{STATE_DIR}` is not a directory in the notify pod. The updater may be "
                "fine; this check is not."), args.dry_run)
        except Exception as e:
            print(f"Could not reach Slack either: {e}", file=sys.stderr)
        sys.exit(f"{STATE_DIR} is not readable.")

    known_bad = {int(x) for x in re.findall(r"\d+", os.environ.get("KNOWN_BAD_IDS", ""))}
    facts = collect(collection, datetime.now(timezone.utc),
                    env_int("IN_FLIGHT_MINUTES", 15))

    if args.mode == "alert":
        sys.exit(run_alert(facts, env_int("STALE_HOURS", 10), known_bad,
                           env_int("REPEAT_HOURS", 24), args.dry_run))
    sys.exit(run_digest(facts, known_bad, args.dry_run))


if __name__ == "__main__":
    main()
