//! The `caig` binary: a thin wrapper over [`caig::cli::run`].

use std::process::ExitCode;

fn main() -> ExitCode {
    caig::cli::run()
}
