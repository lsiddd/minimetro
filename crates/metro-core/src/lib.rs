//! Deterministic rules and state; no device or rendering dependencies.
pub mod game;
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
