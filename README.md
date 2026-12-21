# caig — Gateway

`caig` is letter `g` of the `cai` family: **Gateway (all direct calls,
streaming and non-text included)**. It owns direct API calls to model
providers — building a request, sending it, and returning a structured
response or a structured error. Streaming and non-text content (images,
tool use) are part of the contract from the start.

## What it is not

- Not `caih` (harnesses and sessions): `caih` launches worker processes;
  `caig` makes direct API calls and never spawns a worker.
- Not `caim` (matching): `caim` decides which offers fill an order;
  `caig` only executes a call against an offer the caller already picked.
- Not `caik` (key storage): `caig` holds no credentials. Keys arrive from
  the environment or from `caik` at call time.

## Flow position

The `cai` flow is `order -> matching -> orchestrator picks -> slot -> run`.
Direct calls enter at the run step: the orchestrator has picked an offer,
a slot is reserved, and the run issues its model calls through this
gateway.

## Build and check

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo build --release --locked -p caig
```

## Security invariants

- No keys in this repository: credentials come from the environment or
  `caik`, never from files here.
- No free text in errors: failures are structured kinds (see
  `GatewayError::kind`); provider prose never enters an error value.
- Caller-chosen model id: the model comes from a `cai` offer supplied by
  the caller; this crate never picks a model itself.

## Licence

LGPL-3.0-only WITH LGPL-3.0-linking-exception. See `LICENSE` and
`LICENSES/`.
