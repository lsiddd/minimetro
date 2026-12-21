//! Read the Python episode log one line at a time. Only commands and the
//! closing score are needed for playback.
use crate::game::{
    commands::{ActionPlan, GameCommand, MAX_PLAN_ACTIONS},
    maps::CityMap,
};
use serde::Deserialize;
use std::{
    collections::VecDeque,
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
};

#[derive(Debug, Clone)]
pub struct ReplayData {
    pub seed: u64,
    pub city: CityMap,
    pub decisions: VecDeque<(u64, ActionPlan)>,
    pub final_tick: Option<u64>,
    pub expected_score: Option<u64>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum Record {
    Episode {
        schema_version: u64,
        rules_version: Option<u32>,
        seed: u64,
        map: Option<String>,
        mode: Option<String>,
    },
    Decision {
        tick: u64,
        plan: RecordedPlan,
        observation: Option<RecordedObservation>,
    },
    Result {
        tick: Option<u64>,
        ticks: Option<u64>,
        score: Option<serde_json::Number>,
    },
}

#[derive(Deserialize)]
struct RecordedObservation {
    rules_version: Option<u32>,
}

fn check_rules(version: u32, line: usize) -> Result<(), String> {
    if version != crate::game::RULES_VERSION {
        return Err(format!(
            "Replay line {line} requires simulation rules {version} (this engine uses {})",
            crate::game::RULES_VERSION
        ));
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RecordedPlan {
    Plan(ActionPlan),
    Actions(Vec<GameCommand>),
}

impl ReplayData {
    pub fn load(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::read(BufReader::new(file))
    }

    fn read(reader: impl BufRead) -> Result<Self, String> {
        let mut replay: Option<Self> = None;
        let mut rules_known = false;
        for (index, text) in reader.lines().enumerate() {
            let line = index + 1;
            let text = text.map_err(|e| format!("Replay line {line}: {e}"))?;
            if text.trim().is_empty() {
                continue;
            }
            let record =
                serde_json::from_str(&text).map_err(|e| format!("Replay line {line}: {e}"))?;
            match (replay.as_mut(), record) {
                (
                    None,
                    Record::Episode {
                        schema_version,
                        rules_version,
                        seed,
                        map,
                        mode,
                    },
                ) => {
                    if schema_version != 1 {
                        return Err("Unsupported replay version".into());
                    }
                    if let Some(version) = rules_version {
                        check_rules(version, line)?;
                        rules_known = true;
                    }
                    if mode.is_some_and(|mode| !mode.eq_ignore_ascii_case("normal")) {
                        return Err("Replay requires a Normal-mode episode".into());
                    }
                    let city = match map.as_deref() {
                        None => CityMap::London,
                        Some(map) if map.eq_ignore_ascii_case("london") => CityMap::London,
                        Some(map) => map
                            .parse()
                            .map_err(|e| format!("Replay line {line}: {e}"))?,
                    };
                    replay = Some(Self {
                        seed,
                        city,
                        decisions: VecDeque::new(),
                        final_tick: None,
                        expected_score: None,
                    });
                }
                (
                    Some(data),
                    Record::Decision {
                        tick,
                        plan,
                        observation,
                    },
                ) if data.final_tick.is_none() => {
                    // Older recordings carry the simulation rules on each observation.
                    if let Some(version) = observation.and_then(|frame| frame.rules_version) {
                        check_rules(version, line)?;
                        rules_known = true;
                    }
                    if data.decisions.back().is_some_and(|(last, _)| tick < *last) {
                        return Err(format!(
                            "Replay line {line}: decisions must be ordered by tick"
                        ));
                    }
                    let plan = match plan {
                        RecordedPlan::Plan(plan) => plan,
                        RecordedPlan::Actions(actions) => ActionPlan { actions },
                    };
                    if plan.actions.len() > MAX_PLAN_ACTIONS {
                        return Err(format!(
                            "Replay line {line}: plan exceeds {MAX_PLAN_ACTIONS} actions"
                        ));
                    }
                    data.decisions.push_back((tick, plan));
                }
                (Some(data), Record::Result { tick, ticks, score })
                    if data.final_tick.is_none() =>
                {
                    let tick = tick
                        .or(ticks)
                        .ok_or_else(|| format!("Replay line {line}: result is missing its tick"))?;
                    if data.decisions.back().is_some_and(|(last, _)| tick < *last) {
                        return Err("Replay ends before its last decision".into());
                    }
                    data.final_tick = Some(tick);
                    data.expected_score = score
                        .map(|number| {
                            // Python records the integer score as a float in training metrics.
                            number
                                .as_u64()
                                .or_else(|| {
                                    let score = number.as_f64()?;
                                    (score >= 0. && score.fract() == 0. && score < u64::MAX as f64)
                                        .then_some(score as u64)
                                })
                                .ok_or_else(|| format!("Replay line {line}: invalid score"))
                        })
                        .transpose()?;
                }
                _ => return Err(format!("Unexpected replay record at line {line}")),
            }
        }
        let replay = replay.ok_or("Replay has no episode header")?;
        if !rules_known {
            return Err(
                "Replay has no simulation rules version in its header or observations".into(),
            );
        }
        Ok(replay)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADER: &str = r#"{"type":"episode","schema_version":1,"seed":42}"#;
    const DECISION: &str = r#"{"type":"decision","tick":3,"plan":[{"type":"wait"}]}"#;
    const RESULT: &str = r#"{"type":"result","ticks":3,"score":4.0}"#;

    fn current_header() -> String {
        serde_json::json!({
            "type": "episode", "schema_version": 1, "rules_version": crate::game::RULES_VERSION,
            "seed": 42,
        })
        .to_string()
    }

    #[test]
    fn both_plan_formats_and_float_scores_survive_loading() {
        let nested = r#"{"type":"decision","tick":3,"plan":{"actions":[{"type":"wait"}]},"observation":{"tick":3}}"#;
        let header = current_header();
        let source = [header.as_str(), "", DECISION, nested, RESULT].join("\n");
        let data = ReplayData::read(source.as_bytes()).unwrap();
        assert_eq!(data.seed, 42);
        assert_eq!(data.final_tick, Some(3));
        assert_eq!(data.expected_score, Some(4));
        assert_eq!(data.decisions.len(), 2);
        assert_eq!(data.decisions[0], data.decisions[1]);
        assert_eq!(data.decisions[0].1.actions, [GameCommand::Wait]);
        let unfinished = ReplayData::read(header.as_bytes()).unwrap();
        assert_eq!(unfinished.final_tick, None);
    }

    #[test]
    fn reject_mismatched_rules_in_a_header_or_a_legacy_decision_observation() {
        for old_rules in [2, 3, 4] {
            let wrong_header = serde_json::json!({
                "type": "episode", "schema_version": 1, "rules_version": old_rules, "seed": 42,
            });
            let legacy = serde_json::json!({
                "type": "decision", "tick": 3, "plan": [{"type": "wait"}],
                "observation": {"rules_version": old_rules},
            });
            for source in [
                wrong_header.to_string(),
                format!("{HEADER}\n{legacy}"),
                format!("{}\n{legacy}", current_header()),
            ] {
                assert!(
                    ReplayData::read(source.as_bytes())
                        .unwrap_err()
                        .contains(&format!("requires simulation rules {old_rules}"))
                );
            }
        }
        assert!(ReplayData::read(current_header().as_bytes()).is_ok());
    }

    #[test]
    fn unversioned_episodes_cannot_be_replayed_under_assumed_rules() {
        let source = [HEADER, DECISION, RESULT].join("\n");
        for source in [HEADER, source.as_str()] {
            assert!(
                ReplayData::read(source.as_bytes())
                    .unwrap_err()
                    .contains("no simulation rules version")
            );
        }
    }

    #[test]
    fn normal_mode_recordings_accept_every_city_and_preserve_legacy_london_headers() {
        for city in CityMap::ALL {
            let header = serde_json::json!({
                "type": "episode", "schema_version": 1, "rules_version": crate::game::RULES_VERSION,
                "seed": 42, "map": city, "mode": "Normal",
            })
            .to_string();
            assert_eq!(ReplayData::read(header.as_bytes()).unwrap().city, city);
        }
        for header in [
            HEADER,
            r#"{"type":"episode","schema_version":1,"seed":42,"map":"lOnDoN"}"#,
        ] {
            let observed = serde_json::json!({
                "type": "decision", "tick": 0, "plan": [{"type": "wait"}],
                "observation": {"rules_version": crate::game::RULES_VERSION},
            });
            let source = format!("{header}\n{observed}");
            assert_eq!(
                ReplayData::read(source.as_bytes()).unwrap().city,
                CityMap::London
            );
        }
        for (key, invalid) in [("map", "Unknown"), ("mode", "Creative")] {
            let mut header: serde_json::Value = serde_json::from_str(&current_header()).unwrap();
            header[key] = invalid.into();
            assert!(ReplayData::read(header.to_string().as_bytes()).is_err());
        }
    }

    #[test]
    fn a_receipt_must_describe_one_ordered_episode() {
        for suffix in [
            vec![RESULT, DECISION],
            vec![RESULT, RESULT],
            vec![DECISION, r#"{"type":"result","tick":2}"#],
            vec![r#"{"type":"result","score":0}"#],
            vec![r#"{"type":"result","tick":0,"score":1.5}"#],
            vec![r#"{"type":"result","tick":0,"score":"zero"}"#],
        ] {
            let source = format!("{}\n{}", current_header(), suffix.join("\n"));
            assert!(ReplayData::read(source.as_bytes()).is_err(), "{source}");
        }
    }
}
