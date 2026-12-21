#!/usr/bin/env bash
# Release-build gate for the `caig` binary: compile it in the release
# profile, locked.
set -eu
cargo build --release --locked -p caig --bin caig
