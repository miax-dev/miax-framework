# Supervisor control protocol v1.0

See [the protocol reference](../supervisor-protocol.md) for negotiation,
framing, commands, and operation semantics. The [JSON Schema](supervisor-control-v1.schema.json)
describes individual decoded frames; it does not validate stream sequencing,
version negotiation, duplicate requests, or command-specific parameter rules.
The schema permits additive fields and does not change runtime validation.

The [shared exchange](fixtures/supervisor-control-v1.jsonl) contains one
LF-terminated JSON object per line. It covers version negotiation, status,
operation acceptance, progress, terminal results, polling and errors. The
fixture uses fixed IDs and illustrative process values, not live state.
