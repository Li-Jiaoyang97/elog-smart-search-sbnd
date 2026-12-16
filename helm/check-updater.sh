#!/usr/bin/env bash
#
# check-updater.sh — one-command health report for the elog-search index updater.
#
# "Job Succeeded" is not the same as "the index is current": run_update.py exits 0
# even when it drops entries, so this checks four things instead of one:
#
#   1. the CronJob is not suspended
#   2. a run succeeded recently enough (default: within 10h, 8-hourly + grace)
#   3. the most recent Job is Complete, not Failed or still Active
#   4. that run's own summary line — failed= must be 0, and the IDs it parked
#      for retry must all be ones we already know are unparseable
#
# Exit codes are Nagios/Icinga conventional, so this drops into any alarm:
#   0 OK   1 WARNING   2 CRITICAL   3 UNKNOWN (cannot reach the cluster)
#
# Usage:
#   ./check-updater.sh              # full report
#   ./check-updater.sh -q           # one verdict line, for cron/alerting
#   STALE_HOURS=48 ./check-updater.sh
#
# Env:
#   NAMESPACE    default: the current oc project
#   CRONJOB      default: elog-search-updater
#   STALE_HOURS  default: 10
#   KNOWN_BAD    comma-separated IDs that fail every run and are not news.
#                Default: 911,5342,19262 — malformed XML in ECL ("mismatched
#                tag: line 9, column 4"); they are re-tried nightly and will
#                keep failing until ECL fixes those entries. Empty it to see
#                every parked ID as a warning.

set -uo pipefail

CRONJOB="${CRONJOB:-elog-search-updater}"
STALE_HOURS="${STALE_HOURS:-10}"
KNOWN_BAD="${KNOWN_BAD-911,5342,19262}"
QUIET=0
[ "${1:-}" = "-q" ] && QUIET=1

# A namespace name never contains whitespace, so a plain string splits safely
# and avoids bash 3.2 choking on an empty array under `set -u`.
NS=""
[ -n "${NAMESPACE:-}" ] && NS="-n $NAMESPACE"

rc=0
bump() { [ "$1" -gt "$rc" ] && rc="$1"; return 0; }

say()  { [ "$QUIET" -eq 1 ] || printf '%s\n' "$*"; }
line() { # line <OK|WARN|CRIT> <label> <detail>
  local tag="$1" label="$2"; shift 2
  case "$tag" in OK) bump 0;; WARN) bump 1;; CRIT) bump 2;; esac
  say "$(printf '  %-5s %-22s %s' "$tag" "$label" "$*")"
}

# ISO-8601 (Zulu) -> epoch seconds, on both BSD and GNU date.
to_epoch() {
  date -u -j -f '%Y-%m-%dT%H:%M:%SZ' "$1" '+%s' 2>/dev/null \
    || date -u -d "$1" '+%s' 2>/dev/null
}

# ── 1. cluster reachable ─────────────────────────────────────────────────────
cj_json="$(oc get cronjob "$CRONJOB" $NS -o json 2>&1)"
if [ $? -ne 0 ]; then
  echo "UNKNOWN: cannot read cronjob/$CRONJOB — $(printf '%s' "$cj_json" | head -1)"
  echo "         (oc login, or set NAMESPACE / CRONJOB)"
  exit 3
fi

jq_get() { printf '%s' "$cj_json" | python3 -c "import json,sys;d=json.load(sys.stdin);print(eval(sys.argv[1],{'d':d}) or '')" "$1" 2>/dev/null; }

suspend="$(jq_get "d['spec'].get('suspend')")"
last_sched="$(jq_get "d['status'].get('lastScheduleTime')")"
last_ok="$(jq_get "d['status'].get('lastSuccessfulTime')")"
active="$(jq_get "len(d['status'].get('active',[]))")"
schedule="$(jq_get "d['spec'].get('schedule')")"

say "CronJob $CRONJOB  (schedule: $schedule)"

# ── 2. not suspended ─────────────────────────────────────────────────────────
if [ "$suspend" = "True" ] || [ "$suspend" = "true" ]; then
  line CRIT suspended "the CronJob is suspended — no runs are being scheduled"
else
  line OK   suspended "no"
fi

# ── 3. a run succeeded recently ──────────────────────────────────────────────
now="$(date -u '+%s')"
if [ -z "$last_ok" ]; then
  line CRIT "last success" "never — the CronJob has no successful run on record"
else
  ok_epoch="$(to_epoch "$last_ok")"
  age_h=$(( (now - ok_epoch) / 3600 ))
  if [ "$age_h" -gt "$STALE_HOURS" ]; then
    line CRIT "last success" "$last_ok — ${age_h}h ago, over the ${STALE_HOURS}h threshold"
  else
    line OK   "last success" "$last_ok (${age_h}h ago)"
  fi
fi
[ "${active:-0}" != "0" ] && line OK running "$active job(s) in flight right now"

# ── 4. the newest Job finished cleanly ───────────────────────────────────────
job="$(oc get jobs $NS \
        -o jsonpath="{range .items[?(@.metadata.ownerReferences[0].name=='$CRONJOB')]}{.metadata.creationTimestamp}{' '}{.metadata.name}{'\n'}{end}" \
        2>/dev/null | sort | tail -1 | awk '{print $2}')"

if [ -z "$job" ]; then
  line WARN "last job" "no Job from this CronJob is still in history (check history limits)"
else
  jstat="$(oc get job "$job" $NS -o jsonpath='{.status.succeeded}/{.status.failed}' 2>/dev/null)"
  case "$jstat" in
    1/*)  line OK   "last job" "$job — Complete" ;;
    */0|*/) line WARN "last job" "$job — not complete (succeeded/failed = $jstat)" ;;
    *)    line CRIT "last job" "$job — FAILED (succeeded/failed = $jstat)" ;;
  esac

  # ── 5. what that run actually did ──────────────────────────────────────────
  log="$(oc logs "job/$job" $NS 2>/dev/null)"
  done_line="$(printf '%s' "$log"  | grep -F 'Done.  Stored:' | tail -1)"
  run_line="$(printf '%s' "$log"   | grep -F 'This run: absent=' | tail -1)"
  retry_line="$(printf '%s' "$log" | grep -F 'recorded in the checkpoint for retry' | tail -1)"

  if [ -z "$done_line" ]; then
    line CRIT summary "the run produced no 'Done.' line — it died before finishing"
  else
    line OK summary "${done_line#*INFO - }"

    failed_n="$(printf '%s' "$run_line" | sed -n 's/.*failed=\([0-9]*\).*/\1/p')"
    if [ "${failed_n:-0}" -gt 0 ]; then
      line CRIT "failed entries" "$failed_n real entr(ies) were not ingested this run"
    else
      line OK "failed entries" "0 — nothing real was lost this run"
    fi

    if [ -n "$retry_line" ]; then
      ids="$(printf '%s' "$retry_line" | sed -n 's/.*\[\(.*\)\].*/\1/p' | tr -d ' ')"
      unknown=""
      IFS=',' read -ra arr <<< "$ids"
      for id in "${arr[@]}"; do
        [ -z "$id" ] && continue
        case ",$KNOWN_BAD," in *",$id,"*) ;; *) unknown="$unknown${unknown:+,}$id" ;; esac
      done
      if [ -n "$unknown" ]; then
        line WARN "parked for retry" "NEW unparseable ID(s): $unknown  (known-bad: ${KNOWN_BAD:-none})"
      else
        line OK "parked for retry" "only the known-bad IDs (${KNOWN_BAD:-none}) — no new breakage"
      fi
    else
      line OK "parked for retry" "none"
    fi
  fi
fi

case "$rc" in
  0) verdict="OK: updater is healthy" ;;
  1) verdict="WARNING: updater ran, but something needs a look" ;;
  2) verdict="CRITICAL: the index is not being kept current" ;;
esac
say ""
echo "$verdict"
exit "$rc"
