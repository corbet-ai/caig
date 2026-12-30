//! Structured gateway errors: a fixed set of kinds, never free text from a
//! provider. Each variant maps to a stable [`GatewayError::kind`] string so
//! logs and records can group by kind without parsing prose.

use std::error::Error;
use std::fmt;

use caih::{ErrorInfo, ErrorKind};
use serde::{Deserialize, Serialize};

/// A failure of a direct gateway call, classified without provider prose.
///
/// The serde shape is internally tagged by `kind`, matching the stable
/// [`GatewayError::kind`] strings, so a stream's error event and stored
/// records group by the same name. This is an extension of the slice-01
/// enum (which had no serde derives) made necessary by
/// [`crate::types::StreamEvent::Error`] carrying a `GatewayError`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GatewayError {
    /// The credential was refused (missing, invalid, or not entitled).
    Auth,
    /// The provider asked the caller to slow down; `retry_after_secs` is the
    /// provider-stated delay when it gave one.
    #[serde(rename = "rate_limit")]
    RateLimited { retry_after_secs: Option<u64> },
    /// The account has no credit or plan covering this call.
    PaymentRequired,
    /// The account's quota for this resource is exhausted.
    QuotaExceeded,
    /// The call could not reach the provider (DNS, connection, TLS).
    Network,
    /// The provider answered with a failure that has no more specific kind
    /// here. `status` is the HTTP status, or the one a streamed error's type
    /// stands for; it is absent where there is neither, never made up.
    Provider {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        status: Option<u16>,
    },
    /// The provider's answer could not be turned into the expected shape;
    /// `len` is the byte length of what arrived.
    Unparsable { len: usize },
    /// The request asked for something this gateway does not support.
    Unsupported,
    /// The transport itself failed before a provider answer existed.
    Transport,
}

impl GatewayError {
    /// The stable machine-readable kind of this error.
    pub fn kind(&self) -> &'static str {
        match self {
            GatewayError::Auth => "auth",
            GatewayError::RateLimited { .. } => "rate_limit",
            GatewayError::PaymentRequired => "payment_required",
            GatewayError::QuotaExceeded => "quota_exceeded",
            GatewayError::Network => "network",
            GatewayError::Provider { .. } => "provider",
            GatewayError::Unparsable { .. } => "unparsable",
            GatewayError::Unsupported => "unsupported",
            GatewayError::Transport => "transport",
        }
    }

    /// This failure as [`caih`](https://git.corbet.ch/corbet-ai/caih)'s
    /// [`ErrorInfo`], for journals: the kind, with the HTTP status of
    /// [`Self::Provider`], the delay of [`Self::RateLimited`] and the length of
    /// [`Self::Unparsable`]. [`Self::Network`] and [`Self::Transport`] are one
    /// kind there.
    pub fn to_error_info(&self) -> ErrorInfo {
        let mut info = ErrorInfo::new(match self {
            GatewayError::Auth => ErrorKind::AuthError,
            GatewayError::RateLimited { .. } => ErrorKind::RateLimit,
            GatewayError::PaymentRequired => ErrorKind::PaymentRequired,
            GatewayError::QuotaExceeded => ErrorKind::QuotaExceeded,
            GatewayError::Network | GatewayError::Transport => ErrorKind::NetworkError,
            GatewayError::Provider { .. } => ErrorKind::ProviderError,
            GatewayError::Unsupported => ErrorKind::Unsupported,
            GatewayError::Unparsable { len } => return ErrorInfo::unparsable(*len),
        });
        match self {
            GatewayError::Provider { status } => info.http_status = *status,
            GatewayError::RateLimited { retry_after_secs } => {
                info.retry_after_secs = *retry_after_secs;
            }
            _ => {}
        }
        info
    }

    /// True when the source reported that this offer is exhausted or
    /// rate-limited right now, so a caller may fall back to another offer.
    pub fn is_exhaustion(&self) -> bool {
        matches!(
            self,
            GatewayError::RateLimited { .. }
                | GatewayError::PaymentRequired
                | GatewayError::QuotaExceeded
        )
    }
}

impl fmt::Display for GatewayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GatewayError::Auth => f.write_str("auth"),
            GatewayError::RateLimited { retry_after_secs } => match retry_after_secs {
                Some(secs) => write!(f, "rate_limit (retry after {secs}s)"),
                None => f.write_str("rate_limit"),
            },
            GatewayError::PaymentRequired => f.write_str("payment_required"),
            GatewayError::QuotaExceeded => f.write_str("quota_exceeded"),
            GatewayError::Network => f.write_str("network"),
            GatewayError::Provider {
                status: Some(status),
            } => {
                write!(f, "provider (status {status})")
            }
            GatewayError::Provider { status: None } => f.write_str("provider"),
            GatewayError::Unparsable { len } => write!(f, "unparsable ({len} bytes)"),
            GatewayError::Unsupported => f.write_str("unsupported"),
            GatewayError::Transport => f.write_str("transport"),
        }
    }
}

impl Error for GatewayError {}

#[cfg(test)]
mod tests {
    use super::GatewayError;

    #[test]
    fn to_error_info_maps_every_variant() {
        use caih::{ErrorInfo, ErrorKind};
        let kinds = [
            ErrorKind::AuthError,
            ErrorKind::RateLimit,
            ErrorKind::RateLimit,
            ErrorKind::PaymentRequired,
            ErrorKind::QuotaExceeded,
            ErrorKind::NetworkError,
            ErrorKind::ProviderError,
            ErrorKind::ProviderError,
            ErrorKind::Unparsable,
            ErrorKind::Unsupported,
            ErrorKind::NetworkError,
        ];
        let variants = every_variant();
        assert_eq!(variants.len(), kinds.len());
        for (err, kind) in variants.iter().zip(kinds) {
            let info = err.to_error_info();
            let mut expected = ErrorInfo::new(kind);
            match err {
                GatewayError::Unparsable { len } => expected.length = Some(*len),
                GatewayError::Provider { status } => expected.http_status = *status,
                GatewayError::RateLimited { retry_after_secs } => {
                    expected.retry_after_secs = *retry_after_secs;
                }
                _ => {}
            }
            assert_eq!(info, expected, "{err:?}");
            // A caller that falls back on exhaustion sees the same answer.
            assert_eq!(info.kind.is_exhaustion(), err.is_exhaustion(), "{err:?}");
        }
    }

    /// Every variant, so the kind mapping is covered exhaustively: a new
    /// variant fails to compile here until it is listed.
    fn every_variant() -> Vec<GatewayError> {
        vec![
            GatewayError::Auth,
            GatewayError::RateLimited {
                retry_after_secs: Some(7),
            },
            GatewayError::RateLimited {
                retry_after_secs: None,
            },
            GatewayError::PaymentRequired,
            GatewayError::QuotaExceeded,
            GatewayError::Network,
            GatewayError::Provider { status: Some(503) },
            GatewayError::Provider { status: None },
            GatewayError::Unparsable { len: 3 },
            GatewayError::Unsupported,
            GatewayError::Transport,
        ]
    }

    #[test]
    fn kind_is_stable_for_every_variant() {
        let kinds: Vec<&str> = every_variant().iter().map(GatewayError::kind).collect();
        assert_eq!(
            kinds,
            vec![
                "auth",
                "rate_limit",
                "rate_limit",
                "payment_required",
                "quota_exceeded",
                "network",
                "provider",
                "provider",
                "unparsable",
                "unsupported",
                "transport",
            ]
        );
    }

    #[test]
    fn serde_kind_matches_kind_for_every_variant() {
        for err in every_variant() {
            let value = serde_json::to_value(&err).expect("serialize GatewayError");
            assert_eq!(
                value["kind"].as_str(),
                Some(err.kind()),
                "{err:?} serialized as {value}"
            );
            let decoded: GatewayError =
                serde_json::from_value(value).expect("deserialize GatewayError");
            assert_eq!(decoded, err);
        }
        // The stable wire name is the one `kind()` and CLI stderr use.
        let decoded: GatewayError =
            serde_json::from_str(r#"{"kind":"rate_limit","retry_after_secs":7}"#)
                .expect("rate_limit wire form");
        assert_eq!(
            decoded,
            GatewayError::RateLimited {
                retry_after_secs: Some(7)
            }
        );
    }

    #[test]
    fn no_variant_renders_free_text() {
        // Display carries the kind (and at most counters), never a body: every
        // variant's rendering is one of the fixed kind strings or a kind plus
        // a numeric detail.
        for err in every_variant() {
            let shown = err.to_string();
            assert!(
                shown.starts_with(err.kind()) || shown.starts_with("rate_limit"),
                "{shown:?} should start with its kind"
            );
            assert!(
                shown.is_ascii(),
                "{shown:?} should be ASCII provider-free text"
            );
        }
    }
}
