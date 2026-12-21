#!/usr/bin/env bash
# Release-build gate for the `caig` library: compile it in the release
# profile, locked. The `caig` binary target arrives with a later slice; until
# then this builds the library (`-p caig`).
set -eu
cargo build --release --locked -p caig
