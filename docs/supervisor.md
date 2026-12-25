# Supervisor service

`miax-supervisor` (crate at `supervisor/service`) is the optional MIAX
supervisor binary. It runs one application-configured runtime process and
optional auxiliary services (such as a database), recovers them after crashes, keeps bounded logs and incident bundles, and serves the
[control protocol](supervisor-protocol.md) over a Unix-domain socket. It is
application-neutral: the consuming application writes the configuration and
installs the service.

```sh
miax-supervisor --config /path/to/supervisor.toml
miax-supervisor --version
```

SIGTERM or SIGINT stops the control server, stops the runtime and then the
services gracefully, and records a clean shutdown.

`--version` and `supervisor.version` report the binary's product version.
Standalone MIAX builds default to the supervisor crate version; a consuming
product sets `ROSCOE_SUPERVISOR_VERSION` for Cargo builds so the reported
version matches its package directory and release metadata.

## Library composition

The binary is a minimal CLI over `miax_supervisor::service::run(config_path)`.
Consumers can instead implement `service::Supervisor` and call
`service::run_with(config_path, &supervisor)`. Its methods have defaults:

- `configure_packages(config, packages, supervisor_log)` can customize the
  effective package configuration before the package service starts. It is
  called only when package management is configured; the original config file
  is not changed. The resulting package configuration is validated.
- `start_runtime(config, state, supervisor_log, runtime_log)` returns an
  `Arc<dyn ManagedRuntime>`. The default starts `RuntimeManager`; a consumer can
  compose, wrap or replace runtime behavior, returning startup failures explicitly.
- `controller(runtime, packages)` returns an `Arc<dyn RuntimeController>`.
  The default routes runtime commands and optional package commands.

`ManagedRuntime` extends the control contract with `shutdown`, `suspend` and
`resume(trial)`. Package activation and service cleanup use that same supplied
runtime. Custom implementations must preserve trial activation/rollback and
complete their shutdown before returning. `DefaultSupervisor` uses the defaults;
no separate forwarding factory is needed.

The shared runner retains instance locking, session/incident records, logging,
signal handling, package recovery, runtime startup/shutdown, socket authorization
and launcher-aware status. It returns `Exit::Stopped` or `Exit::HandOver`; the
host maps handover to `HANDOVER_EXIT_CODE` so `miax-launcher` can switch versions.
This is a composition seam, not a dynamic module-replacement API.

## Configuration

Replace the example paths with locations appropriate for your application and
service account.

```toml
[control]
socket = "/path/to/assistant/run/supervisor.sock"
socket_mode = 0o666            # default 0o600; access is enforced by peer credentials
allowed_groups = ["admin"]     # root and the supervisor's own user are always allowed
allowed_users = []

[runtime]
command = ["/path/to/runtime"]  # executable and arguments
working_directory = "/path/to/data"   # optional
environment = { NAME = "value" }      # added to the inherited environment
autostart = true               # default true; start on launch unless disabled
stop_timeout_secs = 20         # default 20; SIGTERM to the process group, then SIGKILL

[runtime.readiness]            # optional; without it the runtime is ready once spawned
url = "http://127.0.0.1:8000/health/ready"   # HTTP 200 = ready; http:// only
timeout_secs = 60
interval_ms = 250

[runtime.health]               # used when runtime.readiness is configured
interval_secs = 15             # check readiness while running
timeout_secs = 5               # total time allowed for one probe
failure_threshold = 3          # consecutive failures before a recovery restart

[recovery]                     # optional; defaults shown
initial_delay_ms = 1000        # first retry delay, doubling per consecutive failure
max_delay_secs = 60
max_attempts = 5               # recovery attempts before needs_repair
stable_after_secs = 300        # running this long resets the failure count

[logs]
directory = "/path/to/assistant/logs"
max_bytes = 10485760           # default 10 MiB per file
max_files = 5                  # default 5, including the active file

[incidents]
keep = 10                      # default 10

[state]
directory = "/path/to/assistant/state"

[packages]                     # optional; enables the package commands
catalog_url = "https://downloads.example.com/catalog.json"
components_directory = "/path/to/assistant/components"
channel = "stable"             # default "stable"
trusted_keys = [{ key_id = "release-2026", public_key = "<base64 Ed25519>" }]
runtime_package = "example-runtime"   # optional; package the runtime command runs
check_interval_hours = 24      # optional; background update check, off by default

[[services]]                   # optional, repeatable; started in order before the runtime
name = "postgres"              # letters, digits, '-' or '_'; logs go to service-<name>.log
command = ["/path/to/postgres", "-D", "/path/to/data"]
prepare = ["/path/to/prepare"] # optional; idempotent command run before every start
working_directory = "/path"    # optional
environment = { NAME = "value" }
stop_signal = "int"            # term (default), int or quit; sent to the main process
stop_timeout_secs = 20         # then SIGKILL to the process group

[services.readiness]           # optional; without it the service is ready once spawned
tcp = "127.0.0.1:5432"         # accepting TCP connections = ready
timeout_secs = 60
interval_ms = 250
```

Unknown sections (for example `[launcher]`) are ignored. The `[packages]`
fields are described in the [package catalog](package-catalog.md#configuration).

When `runtime_package` is set, `runtime.command` should point at that
package's active version, `<components_directory>/<runtime_package>/current/<entry>`,
so installing, updating, or rolling back the package changes what the runtime
runs. The supervisor stops the runtime before activating a new version, starts
it afterwards, and rolls back to the previous version when the new one does
not become ready. Interrupted package operations are finished or undone at
supervisor start before the runtime is started. The periodic check only
records available updates in `status.packages`; it never installs.

## Runtime process

The runtime runs in its own process group with stdin closed; stdout and stderr
are captured into `runtime.log`. A stop sends SIGTERM to the group and SIGKILL
after `stop_timeout_secs`. When `[runtime.readiness]` is configured, the
supervisor continues polling that endpoint every `runtime.health.interval_secs`
(default 15 seconds), with a total timeout of `runtime.health.timeout_secs`
(default 5 seconds). Only HTTP 200 is healthy. Three consecutive failures by
default stop the runtime and enter the existing recovery backoff; the resulting
restart increments the same persisted failure count and is bounded by
`[recovery].max_attempts`. A successful probe resets the consecutive health
failure count. Polls run separately from the control worker, so a slow request
does not block control commands. Lifecycle states, commands and recovery are
described in the
[control protocol](supervisor-protocol.md#runtime-and-supervisor-lifecycle).

## Services

Each service runs in its own process group with stdin closed and output
captured into `service-<name>.log`. At startup the supervisor runs `prepare`,
starts the service and waits for readiness; a service that is not ready in
time is logged and the runtime starts anyway, so the runtime must tolerate a
temporarily unavailable service. A service that exits is restarted with the
`[recovery]` backoff; after `max_attempts` consecutive failures it is left
stopped and the failure is logged. Services are stopped in reverse order after
the runtime. Services are not exposed through the control protocol.

## Logs and incidents

`supervisor.log`, `runtime.log` and (when launched by `miax-launcher`)
`launcher.log` in the logs directory rotate by size
(`name.log.1` is the most recent rotated file). The supervisor log records
lifecycle events as JSON lines using the shared observability record fields
(`time`, `level`, `component`, `logger`, `event`, `message`, and `attributes`).
Health failures and health-triggered restarts have the events
`health.check.failed` and `runtime.health.restart`. It never records
environment values, command arguments, secrets, or conversation content. The
runtime is responsible for keeping such content out of its own output.

The launcher reads the same `[logs]` directory and size/count limits (defaults:
10 MiB per file, five files including the active file). Its own messages and
both supervisor stdout/stderr streams share one serialized rotating writer,
independent of the supervisor's runtime/package machinery. Pipe readers use
bounded buffers, including output without newlines, and drain before handover.
An existing oversized launcher log retains only its newest bounded suffix on
adoption. Log-open/read/write/rotation failures are explicit; startup failures
before logging is available are also sent to the OS syslog, and capture failure
stops the child rather than silently losing its output.

Service managers must not independently append to `launcher.log`: the launcher
owns that file. Use the OS system log for failures before launcher log setup.
Custom configurations omitting `[logs]` retain inherited output, leaving logging
and rotation to their service manager.

The state directory holds `disabled` (persistent disable flag),
`recovery.json` (consecutive failures and the boot they belong to),
`session.json` (current supervisor run), `clean-shutdown` (written on a clean
exit), `status.json` (last status snapshot), and `supervisor.lock`.

If the previous run did not record a clean shutdown, the next start writes
`incidents/<UTC timestamp>/` under the logs directory before appending to the
logs. A bundle contains the last 256 KiB of each log (`*.log.tail`) and
`incident.json` with the time, previous session, versions (supervisor, protocol,
runtime executable and its resolved path), persisted state and recent package
operation history. Only the newest `incidents.keep` bundles are retained.

History is captured **before** the new supervisor recovers interrupted work.
`operations.receipts` includes the latest 32 persisted requests/results, with
command, times, state, sequence, percentage, supervisor handover target and
stable error code. `operations.journal` includes the last 32 readable journal
records, including interrupted staging/activation. Both are bounded independently:
receipt input is capped at 4 MiB, journal input at its last 256 KiB; package lists
are limited to 32 entries per receipt and text metadata to 128 characters.
Truncation, missing files, unreadable/corrupt receipts and malformed journal
records have explicit status fields; an unavailable history does not prevent
capturing the other diagnostic evidence. Free-form operation messages, artifact
URLs, staging paths, environment and runtime-result payloads are not copied.
Older receipts without command/update timestamps remain readable.

## Launcher and self-update

`miax-launcher` (crate `supervisor/launcher`) is a minimal process that the
service manager starts instead of the supervisor:

```sh
miax-launcher --config /path/to/supervisor.toml
```

It reads the same configuration file: its own section plus `[state]`,
`[control]` and optional `[logs]`.

```toml
[launcher]
versions_directory = "/path/to/assistant/components/supervisor"
executable = "miax-supervisor"  # default; path inside <versions_directory>/<version>/
health_timeout_secs = 30        # default 30
stop_timeout_secs = 30          # default 30; SIGTERM, then SIGKILL, for a failed new version
```

Each supervisor version lives in its own directory,
`<versions_directory>/<version>/`. With the package mechanism this is the
`supervisor` package's directory (`<components>/<id>/<version>/`); the launcher
does not use the package's `current` symlink but keeps its own pointers.

The launcher starts the current supervisor with `--config <same path>` and the
environment `MIAX_LAUNCHER=1`, forwards SIGTERM and SIGINT to it, and exits with
the supervisor's exit code (128 + signal if it was killed by a signal), so the
service manager's keep-alive policy restarts both. It does not touch the
runtime, so it can bring back a supervisor when the runtime is unavailable.

### State

`<state>/launcher.json` (atomic writes) records:

- `current` and `previous`: `{version, path}` of the supervisor to start and the
  known-good version before it; `path` is the resolved executable;
- `switching`: set while a newly selected version has not yet reported healthy,
  with the versions to restore;
- `failed`: versions that failed to become healthy (`version`, `reason`, `at`);
- `notice`: a short message about the last rejected or rolled-back switch.

Without a usable `current`, the launcher uses `previous`, then the highest
installed version that contains `executable` (versions that failed last). A
fresh installation therefore only needs to place the first version under
`versions_directory`. `<state>/launcher.lock` prevents two launchers on one
state directory.

### Hand-over

1. The package mechanism installs the new supervisor into its own version
   directory and verifies it (signed catalog, SHA-256). Installing, updating,
   or rolling back a package of kind `supervisor` does this; set the
   launcher's `versions_directory` to that package's directory,
   `<components_directory>/<supervisor package id>`, and `executable` to the
   artifact's entry (default `miax-supervisor`).
2. The package operation persists a provisional handover receipt and remains
   running. After a short grace period the
   supervisor calls `Handover::request_supervisor_switch_with` with the
   version, `<versions_directory>/<version>/<entry>`, the entry's SHA-256 from
   the install manifest, and `retry_failed` when the user explicitly asked for
   a version the launcher recorded as failed:
   it writes `<state>/supervisor-switch.json`
   (`{version, path, sha256?, retry_failed, requested_at}`), shuts down
   gracefully (runtime stopped, clean shutdown recorded) and exits with code
   **75**. The request is refused unless `MIAX_LAUNCHER=1`.
3. The launcher reads and removes the request, then validates it: the version
   is a plain directory name, the executable resolves inside
   `<versions_directory>/<version>/`, is a regular executable file not writable
   by others, matches `sha256` when given, and the version is not in `failed`
   unless `retry_failed` is set. A rejected request keeps the current version
   and sets `notice`.
4. It records `switching`, makes the new version `current` and the old one
   `previous`, and starts the new version.
5. The new version is healthy once its control socket accepts `hello` and
   answers `status` with the expected `supervisor.version` (build metadata
   ignored) within `health_timeout_secs`. The launcher then clears `switching`.
6. If it exits early or does not become healthy, the launcher stops it, adds it
   to `failed`, restores the previous version and starts that. The failed
   version is not retried automatically.

The next supervisor recovers the durable operation receipt. The expected version
completes it successfully; a restored version completes it with an explicit
failure. Clients reconnect and follow the original operation ID, so files being
installed are not reported as a successful supervisor activation prematurely.

The launcher passes `MIAX_LAUNCHER_NOTICE` (the notice) and
`MIAX_LAUNCHER_FAILED_VERSIONS` (comma-separated) to the supervisor. The
supervisor shows the notice as `supervisor.message` when it has no other
message, reports `supervisor.launched_by_launcher`, and skips failed versions
in `check_updates` and in `update` without explicit packages.

The package `current` symlink of the supervisor package is not used by the
launcher, which keeps its own pointers in `launcher.json`. After the launcher
rolls back a failed switch, the supervisor starts with the previous version
and rolls the package back as well, so the package inventory and pruning
(which keeps the current and previous versions) match the running version.

### Interrupted hand-over

- Launcher stopped while a new version was still unconfirmed (`switching` set
  on start): the switch is treated as failed and the previous version is
  restored.
- Switch request present on start (the launcher stopped after the supervisor
  exited): the request is applied as above. The request file is removed before
  the switch is recorded, so a crash in between keeps the running version
  rather than retrying in a loop.
- Exit code 75 without a request: the current version is restarted.

### Exit codes

| Code | Meaning |
| --- | --- |
| supervisor's code | The supervisor exited (crash or requested stop). |
| 64 | Usage error. |
| 70 | No usable supervisor version, or the launcher could not start or record one. |
| 78 | Configuration or state directory error. |

The supervisor exits with 75 only for a hand-over; the launcher consumes it.

### Updating the launcher

The launcher is not replaced by the unprivileged supervisor hand-over. The
application owns its protected replacement and service-definition maintenance.
An application can stage and verify the replacement, get administrator consent
when files differ, stop the service gracefully, then replace the launcher
atomically, check service health and retain a recovery backup.

`miax-launcher --check-supervisor VERSION --config FILE` probes the expected
supervisor without acquiring the launcher's lifetime lock.
`--check-stopped --config FILE` requires both an absent socket and an available
launcher lock, so service maintenance cannot mistake control-server shutdown
for complete process-tree shutdown. The administrator-only
`--maintain-service --config FILE SCRIPT SOURCE LAUNCHER VERSION` runs the
application maintenance script under a separate inherited kernel file lock;
concurrent maintenance is rejected and interruption releases the lock when
the script and its children exit. It does not interpret catalog policy or
replace application files on its own.
