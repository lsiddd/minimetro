//! Original, deterministic stereo timbres; no recorded or licensed game assets.
use crate::{
    application::audio::{AudioCue, AudioProfile},
    game::stations::Shape,
};
use std::f32::consts::TAU;
pub const SAMPLE_RATE: u32 = 48_000;
const SCALE: [f32; 7] = [0., 2., 4., 7., 9., 12., 14.];
fn pitch(root: f32, semitones: f32) -> f32 {
    root * 2.0_f32.powf(semitones / 12.)
}
/// Samples are interleaved L/R and peak-limited to leave room for twelve voices.
pub fn render(cue: AudioCue) -> Vec<f32> {
    render_for(cue, AudioProfile::Generic)
}
/// London uses its declared harmony roles while retaining original synthetic timbres.
/// The audit videos are silent: this is not a claim of perceptual equivalence.
pub fn render_for(cue: AudioCue, profile: AudioProfile) -> Vec<f32> {
    let (mut frequency, duration, brightness, pan) = match cue {
        AudioCue::Station(shape) => {
            let index = Shape::ALL
                .iter()
                .position(|candidate| *candidate == shape)
                .unwrap();
            (pitch(261.63, SCALE[index % 7]), 0.8, 0.3, 0.)
        }
        AudioCue::Train(line) => (
            pitch(130.815, SCALE[line % 7]),
            0.34,
            0.18,
            (line as f32 % 7. - 3.) / 5.,
        ),
        AudioCue::Delivery(line) => (
            pitch(523.26, SCALE[line % 7]),
            0.65,
            0.4,
            (line as f32 % 7. - 3.) / 6.,
        ),
        AudioCue::Boarding(line) => (
            pitch(261.63, SCALE[line % 7]),
            0.22,
            0.12,
            (line as f32 % 7. - 3.) / 6.,
        ),
        AudioCue::Draw => (329.63, 0.18, 0.2, 0.),
        AudioCue::Cancel => (164.815, 0.18, 0.08, 0.),
        AudioCue::Allocate => (261.63, 0.28, 0.25, 0.),
        AudioCue::Speed => (392., 0.12, 0.1, 0.),
        AudioCue::Pulse(line) => (pitch(65.4075, SCALE[line % 7]), 0.5, 0.05, 0.),
        AudioCue::Upgrade => (261.63, 1.4, 0.25, 0.),
        AudioCue::Defeat => (196., 1.5, 0.12, 0.),
    };
    if profile == AudioProfile::London {
        // London profile assignments: four lines use C/E/G/B, three A/D.
        const LONDON_NOTES: [f32; 7] = [130.815, 164.815, 97.999, 246.942, 220., 293.665, 440.];
        match cue {
            AudioCue::Train(line) | AudioCue::Boarding(line) => frequency = LONDON_NOTES[line % 7],
            AudioCue::Delivery(line) => frequency = LONDON_NOTES[line % 7] * 2.,
            AudioCue::Pulse(line) => frequency = LONDON_NOTES[line % 7] * 0.5,
            _ => {}
        }
    }
    let frames = (duration * SAMPLE_RATE as f32) as usize;
    let left = ((1. - pan) * 0.5).sqrt();
    let right = ((1. + pan) * 0.5).sqrt();
    let mut samples = Vec::with_capacity(frames * 2);
    for index in 0..frames {
        let time = duration * index as f32 / (frames - 1) as f32;
        let envelope =
            (time / 0.008).min(1.) * (-time * 5.).exp() * ((duration - time) / 0.035).clamp(0., 1.);
        let wave = match cue {
            AudioCue::Upgrade => {
                [0., 4., 7.]
                    .into_iter()
                    .enumerate()
                    .map(|(index, offset)| {
                        let t = (time - index as f32 * 0.09).max(0.);
                        (TAU * pitch(frequency, offset) * t).sin()
                    })
                    .sum::<f32>()
                    / 3.
            }
            AudioCue::Defeat => (TAU * (frequency * time - 22. * time * time)).sin(),
            _ => {
                let phase = TAU * frequency * time;
                ((phase + brightness * (-time * 9.).exp() * (phase * 2.001).sin()).sin()
                    + brightness * 0.25 * (phase * 3.).sin())
                    / (1. + brightness * 0.25)
            }
        };
        let value = wave * envelope * 0.08;
        samples.extend([value * left, value * right]);
    }
    samples
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_timbre_is_finite_quiet_stereo_and_fades_to_silence() {
        let mut cues = Shape::ALL.map(AudioCue::Station).to_vec();
        for line in 0..7 {
            cues.extend([
                AudioCue::Train(line),
                AudioCue::Delivery(line),
                AudioCue::Boarding(line),
                AudioCue::Pulse(line),
            ]);
        }
        cues.extend([
            AudioCue::Upgrade,
            AudioCue::Defeat,
            AudioCue::Draw,
            AudioCue::Cancel,
            AudioCue::Allocate,
            AudioCue::Speed,
        ]);
        for cue in cues {
            let samples = render(cue);
            assert_eq!(samples.len() % 2, 0);
            assert!(
                samples
                    .iter()
                    .all(|sample| sample.is_finite() && sample.abs() <= 0.08)
            );
            assert!(samples.iter().any(|sample| sample.abs() > 0.01));
            assert_eq!(&samples[..2], &[0., 0.]);
            assert!(
                samples[samples.len() - 2..]
                    .iter()
                    .all(|sample| sample.abs() < 0.00001)
            );
        }
    }
}
