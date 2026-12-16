# Helm chart for the SBND ELog semantic search

An umbrella chart: this chart's own templates are the serving API and its
build objects, and Qdrant comes in as a subchart from upstream.

## What is in here

| Path | What it is |
|---|---|
| `Chart.yaml` | chart metadata; pins the Qdrant subchart to 1.17.1 |
| `values.yaml` | all defaults, with the reasoning for each |
| `values-okd.yaml` | OpenShift overrides, **required on every command** |
| `templates/` | the API Deployment, Service, ConfigMap, models PVC + download Job, ImageStream, BuildConfig |
| `templates/validate.yaml` | fails the render if `values-okd.yaml` was left out |
| `build.sh` | runs a build, tags the image with the commit SHA, prints the deploy command |
| `check-updater.sh` | one-command health report for the updater; Nagios-style exit codes |
| `files/notify_updater.py` | the Slack alerter and daily digest, shipped as a ConfigMap |

The Qdrant StatefulSet, its Services, ConfigMap and ServiceAccount all come
from `qdrant/qdrant` and are not maintained here.

## Why `-f values-okd.yaml` is not optional

The subchart defaults to `runAsUser: 1000`, `runAsGroup: 2000` and
`fsGroup: 3000`. OpenShift allocates a UID range per namespace and
`restricted-v2` rejects any pod that names its own UID, so those three keys
have to be deleted, not changed.

They cannot be deleted from `values.yaml`. Helm ignores a `null` written in a
parent chart's own values file and keeps the subchart's default; a `null` only
deletes when it arrives through `-f` or `--set`. That is the only reason
`values-okd.yaml` exists as a separate file.

`templates/validate.yaml` checks for the keys and fails the render with an
explanatory message, so forgetting the flag is a Helm error rather than a pod
stuck in `CreateContainerConfigError`.

## Install

Prerequisites: `helm` 3.8+ or 4.x and `oc` logged in. The repo is public, so
the in-cluster build clones it with no credential.

```bash
oc login --web https://api.okdprod1.fnal.gov:6443
oc project ai-for-neutrino-detector-ops

helm dependency build helm/          # vendors qdrant-1.17.1.tgz into charts/
helm install elog-search helm/ -f helm/values-okd.yaml --set build.enabled=true --set image.tag=placeholder
```

That first install creates the ImageStream and BuildConfig but cannot start
the API, because no image exists yet. Build one and upgrade:

```bash
./helm/build.sh                      # prints the exact upgrade command
```

`image.tag` has no default and the template calls `required` on it, so an
install can never silently pin `:latest`.

## Check before you apply

```bash
helm lint helm/ --set image.tag=abc1234
helm template elog-search helm/ -f helm/values-okd.yaml --set image.tag=abc1234
oc apply --dry-run=server -f <(helm template elog-search helm/ -f helm/values-okd.yaml --set image.tag=abc1234)
```

The last one is the only check that exercises the cluster's OPA admission
webhook and the SCC. It has not been run yet; everything above it has.

## Pointing at a Qdrant you do not run

```yaml
qdrant:
  enabled: false
qdrantExternalHost: qdrant.some-other-namespace.svc.cluster.local
```

The subchart is skipped and `QDRANT_HOST` takes the external value. The
template fails if `qdrant.enabled` is false and `qdrantExternalHost` is empty.

## Going multi-node

`qdrant.config.cluster.enabled` is `false`, matching how the local index was
built. Raising
`qdrant.replicaCount` on its own gives you a second pod holding none of your
data, because `run_update.py:605` creates the collection with no
`replication_factor`.

The real sequence is:

1. Set `qdrant.config.cluster.enabled: true`
2. Pass `replication_factor=2` in `run_update.py`'s `create_collection` call
3. Rebuild the collection, or replicate the existing shard through Qdrant's
   cluster API
4. Raise `qdrant.replicaCount` and add `qdrant.affinity` podAntiAffinity so
   replicas land on different nodes

Steps 2 and 3 are code and data changes, not chart values.

## Checking that a run worked

```bash
./helm/check-updater.sh        # full report
./helm/check-updater.sh -q     # one verdict line; exit 0 OK / 1 WARN / 2 CRIT / 3 UNKNOWN
```

A green Job is not proof of a good run. `run_update.py` exits 0 even when it
drops entries, so `oc get jobs` showing `Complete` only means the process did
not crash. The script checks the four things that actually matter: the CronJob
is not suspended, a run succeeded within `STALE_HOURS` (10 by default, the
8-hourly schedule plus grace), the newest Job is Complete, and that run's own summary reports
`failed=0` with nothing new parked for retry.

IDs 911, 5342 and 19262 fail to parse on every run — ECL serves malformed XML
for them ("mismatched tag: line 9, column 4") — so they are listed in the
script's `KNOWN_BAD` default and reported as expected rather than as breakage.
A fourth ID appearing there is new breakage and raises a WARNING. Clear
`KNOWN_BAD=` to see all of them.

By hand, the same four checks are:

```bash
oc get cronjob elog-search-updater      # SUSPEND false, LAST SCHEDULE recent
oc get jobs                             # newest elog-search-updater-* is Complete
oc logs job/<newest> | tail -5          # "Done." + "This run: ... failed=0"
```

## Slack alerts and the daily summary

Two CronJobs sit beside the updater, both running `helm/files/notify_updater.py`
out of a ConfigMap:

| CronJob | Default schedule | Posts |
|---|---|---|
| `elog-search-alert` | `50 7,15,23` America/Chicago | Only when a human has to act |
| `elog-search-digest` | `0 8` America/Chicago | Every morning, whatever the news |

The alert job stays silent after a clean run. That is the point of it — the
channel is worth reading precisely because nothing routine goes there. The
digest exists so that silence can be told apart from a notifier that has
quietly died: if the morning summary stops arriving, the alarm itself is broken.

It alerts on **two or more** runs failing in a row, no completed run within
`notify.staleHours`, a run that stopped before printing its
`Done.` line, any entry that exists in ECL but did not make it into the index
(`failed=` above zero), a missing or corrupt checkpoint, and any new ID that
will not parse.

Everything it knows comes off the updater's state volume — the checkpoint and
the per-run logs. It does not talk to the Kubernetes API: that needs a Role
and RoleBinding, which are not grantable at this access level (`oc auth can-i
create roles` → no), and the volume carries what matters anyway. The one thing
lost is seeing a suspended CronJob directly; that surfaces as staleness once
`staleHours` passes, which is the same alert, later. The stale message says so,
and points at `oc get cronjob` first.

Repair, recount and reconcile runs write a log under the same name pattern and
legitimately never print a `Done.` line, so logs are classified by content, not
by being newest. Running `--repair` by hand does not trip the alarm.

A single failed run deliberately does not alert. The updater has three layers
of recovery already: the Job retries once (`updater.backoffLimit`), IDs that
failed to fetch are recorded in the checkpoint and retried on the next run,
and the next run walks from the checkpoint so a missed one costs nothing but a
slightly longer catch-up. One failure is noted in the morning digest instead.
If the following run fails too, the escalation is immediate — and by then the
last success is past `staleHours` anyway, so two independent checks agree.
"New" means not in `notify.knownBadIds` — IDs 911, 5342 and 19262 fail on
every run because ECL serves malformed XML for them, so they are listed there
and reported as expected rather than as breakage.

An unchanged problem is not re-posted for `notify.repeatHours` (24 by default).
Repeating the same message every 8 hours is how a channel gets muted.

### Setting it up

1. Create the Slack channel and add an **Incoming Webhook** app to it
   (Slack → Apps → Incoming Webhooks → Add to Workspace → pick the channel).
2. Put the webhook URL in a Secret, in the same namespace:

   ```bash
   oc create secret generic elog-slack-webhook \
     --from-literal=webhookUrl='https://hooks.slack.com/services/...'
   ```

   Without it the notify pods sit in `CreateContainerConfigError`.
3. `helm upgrade` with the usual flags. Nothing else needs to change.

Test it before trusting it, without posting anything:

```bash
oc create job --from=cronjob/elog-search-digest digest-test
oc logs job/digest-test
```

Or render the message without a webhook at all:

```bash
oc run notify-dryrun --rm -it --restart=Never --image=<image> -- \
  python /opt/notify/notify_updater.py --mode digest --dry-run
```

`--dry-run` prints the Slack payload to stdout and leaves the dedup record and
the digest's baseline untouched.

### Prometheus, as a second line

`notify.prometheusRule.enabled` adds a PrometheusRule with four alerts: Job
failed, no success within `staleHours`, left suspended, and — the one that
matters most — the notifier's own Jobs failing. The Slack notifier knows far
more about what went wrong, because it reads the run's log, but it cannot
report its own failure to start. These rules come from kube-state-metrics,
outside this namespace entirely.

It is off by default because a PrometheusRule here is only evaluated if the
cluster has user-workload monitoring. Check first:

```bash
oc get ns openshift-user-workload-monitoring
oc get crd prometheusrules.monitoring.coreos.com
```

## Inspecting the updater state

The checkpoint, repair state and logs live on the `elog-search-updater-state`
PVC, which only the updater mounts. To read them without waiting for a run:

```bash
oc debug cronjob/elog-search-updater
cat /state/init_checkpoint_Elog_collection_1024_METADATA.json
tail -c 6000 /state/logs/update_*.log
```

`oc debug` clones the CronJob's pod template, volumes included, with a shell in
place of `python run_update.py`, and deletes the pod on exit. Use `tail -c`;
`tail -n` is rejected in that image.

The checkpoint's four counters should add up: `stored + skipped + dropped ==
last_id`. `stored` should also equal the collection's point count in Qdrant.

## Still open

`eclCredentials.externalSecret.enabled` is `false` until the okdprod1 admins
supply the ClusterSecretStore name and the Vault KV path; the Secret
`elog-ecl-credentials` is maintained by hand until then.

There is no Route. OpenWebUI runs in the same namespace and reaches
`elog-search:8000` directly, registered as an OpenAPI tool server, so the API
has no reason to be exposed outside the cluster.
