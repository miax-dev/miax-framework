# Supervisor service

`miax-supervisor` (crate `supervisor/supervisor`) is the optional MIAX
supervisor binary. It runs one application-configured runtime process, recovers
it after crashes, keeps bounded logs and incident bundles, and serves the
[control protocol](supervisor-protocol.md) over a Unix-domain socket. It is
application-neutral: the application (for example Roscoe setup) writes the
configuration and installs the service.

```sh
miax-supervisor --config /path/to/supervisor.toml
miax-supervisor --version
```

SIGTERM or SIGINT stops the control server, stops the runtime gracefully, and
records a clean shutdown.

## Configuration

```toml
[control]
socket = "/Library/Application Support/Roscoe/run/supervisor.sock"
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

[recovery]                     # optional; defaults shown
initial_delay_ms = 1000        # first retry delay, doubling per consecutive failure
max_delay_secs = 60
max_attempts = 5               # recovery attempts before needs_repair
stable_after_secs = 300        # running this long resets the failure count

[logs]
directory = "/Library/Logs/Roscoe"
max_bytes = 10485760           # default 10 MiB per file
max_files = 5                  # default 5, including the active file

[incidents]
keep = 10                      # default 10

[state]
directory = "/Library/Application Support/Roscoe/state"
```

Unknown sections (for example `[packages]`) are ignored by this version.

## Runtime process

The runtime runs in its own process group with stdin closed; stdout and stderr
are captured into `runtime.log`. A stop sends SIGTERM to the group and SIGKILL
after `stop_timeout_secs`. Lifecycle states, commands and recovery are described
in the [control protocol](supervisor-protocol.md#runtime-and-supervisor-lifecycle).

## Logs and incidents

`supervisor.log` and `runtime.log` in the logs directory rotate by size
(`name.log.1` is the most recent rotated file). The supervisor log records
lifecycle events only; it never records environment values, command arguments,
secrets, or conversation content. The runtime is responsible for keeping such
content out of its own output.

The state directory holds `disabled` (persistent disable flag),
`recovery.json` (consecutive failures and the boot they belong to),
`session.json` (current supervisor run), `clean-shutdown` (written on a clean
exit), `status.json` (last status snapshot), and `supervisor.lock`.

If the previous run did not record a clean shutdown, the next start writes
`incidents/<UTC timestamp>/` under the logs directory before appending to the
logs. A bundle contains the last 256 KiB of each log (`*.log.tail`) and
`incident.json` with the time, previous session, versions (supervisor, protocol,
runtime executable and its resolved path) and persisted state. Only the newest
`incidents.keep` bundles are retained. An operation history will be added when
a durable operation journal exists.
