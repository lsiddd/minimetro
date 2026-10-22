//! Small reproducible generator for procedural gameplay; never used for security.
use std::time::{SystemTime, UNIX_EPOCH};

/// Optional reproducible session seed. Kept across NewGame and save/restore.
/// None preserves the normal clock-seeded desktop behavior.
#[derive(
    bevy::prelude::Resource,
    Default,
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
)]
pub struct SessionSeed(pub Option<u64>);

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "u64", into = "u64")]
pub struct Random(u64);
impl TryFrom<u64> for Random {
    type Error = &'static str;
    fn try_from(value: u64) -> Result<Self, Self::Error> {
        (value != 0)
            .then_some(Self(value))
            .ok_or("zero random state")
    }
}
impl From<Random> for u64 {
    fn from(value: Random) -> Self {
        value.0
    }
}
impl Random {
    pub fn seeded(seed: u64) -> Self {
        Self(seed.max(1))
    }
    pub fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1_u32 << 24) as f32
    }
    pub fn index(&mut self, length: usize) -> usize {
        (self.unit() * length as f32) as usize
    }
}
impl Default for Random {
    fn default() -> Self {
        Self::seeded(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(1, |d| d.as_nanos() as u64),
        )
    }
}
