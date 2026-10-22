//! Bounded capture history and serialization shared by GPU and storage adapters.
use bevy::prelude::*;
use std::{io::Write, sync::Arc};

pub const WIDTH: u16 = 640;
pub const HEIGHT: u16 = 400;
pub(crate) const MAX_FRAMES: usize = 64;

#[derive(Clone)]
pub(crate) struct Sample {
    pub(crate) elapsed: f32,
    pub(crate) frame: Arc<gif::Frame<'static>>,
}
#[derive(Clone)]
pub(crate) struct History {
    pub(crate) samples: Vec<Sample>,
    pub(crate) interval: f32,
    pub(crate) next_at: f32,
}
impl Default for History {
    fn default() -> Self {
        Self {
            samples: Vec::new(),
            interval: crate::game::state::DAY_SECONDS,
            next_at: 0.5,
        }
    }
}
impl History {
    pub(crate) fn push(&mut self, sample: Sample) {
        if self.samples.len() == MAX_FRAMES {
            let mut index = 0;
            self.samples.retain(|_| {
                let keep = index % 2 == 0;
                index += 1;
                keep
            });
            self.interval *= 2.;
        }
        self.next_at = sample.elapsed + self.interval;
        self.samples.push(sample);
    }
}
#[derive(serde::Serialize, serde::Deserialize)]
struct ArchivedHistory {
    elapsed: Vec<f32>,
    pub(crate) interval: f32,
    pub(crate) next_at: f32,
    gif: Vec<u8>,
}
impl serde::Serialize for History {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut gif = Vec::new();
        if !self.samples.is_empty() {
            encode(&mut gif, &self.samples).map_err(serde::ser::Error::custom)?;
        }
        ArchivedHistory {
            elapsed: self.samples.iter().map(|sample| sample.elapsed).collect(),
            interval: self.interval,
            next_at: self.next_at,
            gif,
        }
        .serialize(serializer)
    }
}
impl<'de> serde::Deserialize<'de> for History {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error;
        let archive = ArchivedHistory::deserialize(deserializer)?;
        let invalid = || D::Error::custom("invalid timelapse archive");
        if archive.elapsed.len() > MAX_FRAMES
            || !archive.interval.is_finite()
            || archive.interval <= 0.
            || !archive.next_at.is_finite()
            || archive.next_at < 0.
            || archive
                .elapsed
                .iter()
                .any(|time| !time.is_finite() || *time < 0.)
            || archive.elapsed.windows(2).any(|pair| pair[0] > pair[1])
        {
            return Err(invalid());
        }
        let mut samples = Vec::new();
        if !archive.gif.is_empty() {
            let mut decoder = gif::DecodeOptions::new()
                .read_info(archive.gif.as_slice())
                .map_err(D::Error::custom)?;
            if decoder.width() != WIDTH || decoder.height() != HEIGHT {
                return Err(invalid());
            }
            let global = decoder.global_palette().map(<[u8]>::to_vec);
            while let Some(frame) = decoder.read_next_frame().map_err(D::Error::custom)? {
                let elapsed = *archive.elapsed.get(samples.len()).ok_or_else(invalid)?;
                if frame.width != WIDTH
                    || frame.height != HEIGHT
                    || frame.left != 0
                    || frame.top != 0
                {
                    return Err(invalid());
                }
                let palette = frame
                    .palette
                    .as_ref()
                    .or(global.as_ref())
                    .ok_or_else(invalid)?;
                samples.push(Sample {
                    elapsed,
                    frame: Arc::new(gif::Frame::from_palette_pixels(
                        WIDTH,
                        HEIGHT,
                        frame.buffer.to_vec(),
                        palette.clone(),
                        None,
                    )),
                });
            }
        }
        if samples.len() != archive.elapsed.len() {
            return Err(invalid());
        }
        Ok(Self {
            samples,
            interval: archive.interval,
            next_at: archive.next_at,
        })
    }
}
pub(crate) fn encode(writer: impl Write, samples: &[Sample]) -> Result<(), String> {
    let first = samples.first().ok_or("A animação não tem quadros")?;
    let mut encoder = gif::Encoder::new(writer, first.frame.width, first.frame.height, &[])
        .map_err(|e| e.to_string())?;
    encoder
        .set_repeat(gif::Repeat::Infinite)
        .map_err(|e| e.to_string())?;
    for (index, sample) in samples.iter().enumerate() {
        if sample.frame.width != first.frame.width || sample.frame.height != first.frame.height {
            return Err("Os quadros têm tamanhos diferentes".into());
        }
        let mut frame = (*sample.frame).clone();
        frame.delay = if index + 1 == samples.len() {
            200
        } else if index == 0 {
            100
        } else {
            35
        };
        encoder.write_frame(&frame).map_err(|e| e.to_string())?;
    }
    encoder.into_inner().map_err(|e| e.to_string())?;
    Ok(())
}

/// Snapshot adapters request a copy without depending on the GPU plugin.
#[derive(Event, Default)]
pub(crate) struct CaptureHistory {
    pub history: Option<History>,
}
#[derive(Event)]
pub(crate) struct RestoreHistory(pub History);
