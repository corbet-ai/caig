//! Smoke test: the structured error kinds are stable, and the minimal
//! request round-trips through JSON.

use caig::{GatewayError, Request};

#[test]
fn rate_limited_kind_is_stable() {
    let err = GatewayError::RateLimited {
        retry_after_secs: Some(30),
    };
    assert_eq!(err.kind(), "rate_limit");
    assert!(err.is_exhaustion());
}

#[test]
fn request_round_trips_through_json() {
    let request = Request::default_for_test();
    let json = serde_json::to_string(&request).expect("serialise request");
    let back: Request = serde_json::from_str(&json).expect("deserialise request");
    assert_eq!(back, request);
}
