//! Weekly grants and explicit upgrade choices; no rewards while time is paused.
use crate::game::{
    fleet::Fleet,
    network::{MAX_LINES, Network},
    random::Random,
    state::{DAY_SECONDS, GameClock, GameResult, GameState, LifecycleSet},
    terrain::TunnelBudget,
};
use bevy::prelude::*;

pub const WEEKLY_GRACE_SECONDS: f32 = 5.;
pub const WEEK_SECONDS: f64 = DAY_SECONDS * 7.0;
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Upgrade {
    Line,
    Carriage,
    Tunnels,
    Interchange,
    Locomotives,
    Shinkansen,
}
impl Upgrade {
    pub fn index(self) -> usize {
        match self {
            Self::Line => 0,
            Self::Carriage => 1,
            Self::Tunnels => 2,
            Self::Interchange => 3,
            Self::Locomotives => 4,
            Self::Shinkansen => 5,
        }
    }
    pub fn title(self) -> &'static str {
        match self {
            Self::Locomotives => "DUAS LOCOMOTIVAS",
            Self::Shinkansen => "SHINKANSEN",
            Self::Line => "NOVA LINHA",
            Self::Carriage => "VAGÃO",
            Self::Tunnels => "DOIS TÚNEIS",
            Self::Interchange => "INTEGRAÇÃO",
        }
    }
    pub fn description(self) -> &'static str {
        match self {
            Self::Locomotives => "Duas locomotivas convencionais",
            Self::Shinkansen => "Um trem de alta velocidade",
            Self::Line => "Mais uma cor para expandir sua rede",
            Self::Carriage => "Seis lugares extras em uma locomotiva",
            Self::Tunnels => "Duas novas travessias sobre a água",
            Self::Interchange => "Uma estação com 18 lugares e atendimento rápido",
        }
    }
}
#[derive(Resource, Clone, serde::Serialize, serde::Deserialize)]
pub struct WeeklyProgress {
    pub week: u32,
    pub offers: Option<[Upgrade; 2]>,
    pub pending_upgrades: Option<[Upgrade; 2]>,
    /// Locomotive receipt is acknowledged before the equipment choice.
    pub locomotive_pending: bool,
    pub grace_remaining: f32,
    pub chosen: [usize; 6],
    random: Random,
}
impl Default for WeeklyProgress {
    fn default() -> Self {
        Self {
            week: 1,
            offers: None,
            pending_upgrades: None,
            random: Random::default(),
            locomotive_pending: false,
            grace_remaining: 0.,
            chosen: [0; 6],
        }
    }
}
impl WeeklyProgress {
    pub fn seeded(seed: u64) -> Self {
        Self {
            random: Random::seeded(seed),
            ..default()
        }
    }
    pub(crate) fn save_valid(&self) -> bool {
        (1..=10_000_000).contains(&self.week)
            && (0. ..=WEEKLY_GRACE_SECONDS).contains(&self.grace_remaining)
            && (!self.locomotive_pending || self.offers.is_some())
            && (self.pending_upgrades.is_none()
                || self.offers == Some([Upgrade::Locomotives, Upgrade::Shinkansen]))
            && self.chosen.iter().all(|count| *count <= 10_000_000)
    }

    pub fn visible_offers(&self) -> Option<[Upgrade; 2]> {
        if self.locomotive_pending {
            None
        } else {
            self.offers
        }
    }
    pub fn choose(
        &mut self,
        index: usize,
        fleet: &mut Fleet,
        network: &mut Network,
        tunnels: &mut TunnelBudget,
        interchanges: &mut crate::game::interchanges::InterchangeStock,
    ) -> bool {
        self.choose_for_city(
            index,
            fleet,
            network,
            tunnels,
            interchanges,
            crate::game::maps::CityMap::Procedural,
        )
    }
    pub fn choose_for_city(
        &mut self,
        index: usize,
        fleet: &mut Fleet,
        network: &mut Network,
        tunnels: &mut TunnelBudget,
        interchanges: &mut crate::game::interchanges::InterchangeStock,
        city: crate::game::maps::CityMap,
    ) -> bool {
        let Some(offers) = self.visible_offers() else {
            return false;
        };
        let Some(upgrade) = offers.get(index) else {
            return false;
        };
        match upgrade {
            Upgrade::Line => {
                if network.unlocked >= city.rules().maximum_lines {
                    return false;
                }
                network.unlocked += 1;
            }
            Upgrade::Locomotives => fleet.locomotives += 2,
            Upgrade::Shinkansen => {
                fleet.locomotives += 1;
                fleet.shinkansens += 1;
            }
            Upgrade::Carriage => fleet.carriages += 1,
            Upgrade::Tunnels => tunnels.total += 2,
            Upgrade::Interchange => interchanges.total += 1,
        }
        self.chosen[upgrade.index()] += 1;
        self.offers = self.pending_upgrades.take();
        if self.offers.is_none() {
            self.grace_remaining = WEEKLY_GRACE_SECONDS;
        }
        true
    }
}
pub struct ProgressionPlugin;
impl Plugin for ProgressionPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<WeeklyProgress>()
            .init_resource::<Fleet>()
            .add_systems(
                FixedUpdate,
                weekly_reward
                    .after(LifecycleSet)
                    .after(crate::game::modes::EfficiencySet)
                    .run_if(crate::game::state::simulation_running),
            );
    }
}
fn weekly_reward(
    clock: Res<GameClock>,
    result: Res<GameResult>,
    network: Res<Network>,
    mut fleet: ResMut<Fleet>,
    mut weekly: ResMut<WeeklyProgress>,
    mut next: ResMut<NextState<GameState>>,
    mode: (
        Res<crate::game::modes::ModeSelection>,
        ResMut<crate::game::modes::Efficiency>,
        Option<Res<crate::game::maps::MapSelection>>,
    ),
) {
    let (mode, mut efficiency, maps) = mode;
    if mode.active == crate::game::modes::GameMode::Creative {
        return;
    }
    let reward_due = if mode.active == crate::game::modes::GameMode::Endless {
        efficiency.per_day() >= efficiency.next_target()
    } else {
        clock.elapsed >= (weekly.week as f64) * WEEK_SECONDS
    };
    if result.station.is_some() || weekly.offers.is_some() || !reward_due {
        return;
    }
    if mode.active == crate::game::modes::GameMode::Endless {
        efficiency.rewards += 1;
    } else {
        weekly.week += 1;
    }
    let city = maps
        .as_ref()
        .map_or(crate::game::maps::CityMap::Procedural, |m| m.active);
    if city != crate::game::maps::CityMap::Osaka {
        fleet.locomotives += 1;
    }
    weekly.locomotive_pending = city != crate::game::maps::CityMap::Osaka;
    // FromStream and NumLeft confirm London's week and chosen-count fields.
    // GetAssets tests definition.Week <= Clock.Week + 1 (the upcoming week).
    let reward_week = if mode.active == crate::game::modes::GameMode::Endless {
        (clock.day() - 1) / 7 + 1
    } else {
        weekly.week
    };
    let line_available = network.unlocked
        < maps
            .as_ref()
            .map_or(MAX_LINES, |m| m.active.rules().maximum_lines);
    weekly.offers = Some(draw_upgrades(
        &mut weekly,
        city,
        reward_week,
        line_available,
    ));
    if city == crate::game::maps::CityMap::Osaka {
        if mode.active == crate::game::modes::GameMode::Endless {
            if weekly.random.index(2) == 0 {
                fleet.locomotives += 2;
            } else {
                fleet.locomotives += 1;
                fleet.shinkansens += 1;
            }
        } else {
            weekly.pending_upgrades = weekly.offers;
            weekly.offers = Some([Upgrade::Locomotives, Upgrade::Shinkansen]);
        }
    }
    next.set(GameState::Upgrade);
}

impl WeeklyProgress {
    pub(super) fn reseed_training(
        &mut self,
        seed: u64,
        city: crate::game::maps::CityMap,
        unlocked: usize,
    ) {
        self.random = Random::seeded(seed);
        if self.pending_upgrades.is_some() {
            self.pending_upgrades = Some(draw_upgrades(
                self,
                city,
                self.week,
                unlocked < city.rules().maximum_lines,
            ));
        }
    }
}
fn draw_upgrades(
    weekly: &mut WeeklyProgress,
    city: crate::game::maps::CityMap,
    reward_week: u32,
    line_available: bool,
) -> [Upgrade; 2] {
    let mut choices = vec![Upgrade::Carriage, Upgrade::Tunnels];
    if city != crate::game::maps::CityMap::London
        || (reward_week >= 3 && weekly.chosen[Upgrade::Interchange.index()] < 2)
    {
        choices.push(Upgrade::Interchange);
    }
    if line_available {
        choices.push(Upgrade::Line);
    }
    let draw = |random: &mut Random, choices: &[Upgrade]| {
        if city == crate::game::maps::CityMap::London {
            // Confirmed GetAssets f712e0..f713c8: weighted draw without
            // replacement. London's declared weights are 1, .4, 1, .5.
            let weights = choices
                .iter()
                .map(|u| match u {
                    Upgrade::Tunnels => 4,
                    Upgrade::Interchange => 5,
                    _ => 10,
                })
                .collect::<Vec<_>>();
            let mut pick = random.index(weights.iter().sum());
            for (index, weight) in weights.iter().enumerate() {
                if pick < *weight {
                    return index;
                }
                pick -= weight;
            }
            return 0;
        }
        if city != crate::game::maps::CityMap::NewYork {
            return random.index(choices.len());
        }
        // Wiki specifies lower odds, not a numeric probability: use half weight.
        let weights = choices
            .iter()
            .map(|u| {
                if city == crate::game::maps::CityMap::NewYork && *u == Upgrade::Tunnels {
                    1
                } else {
                    2
                }
            })
            .collect::<Vec<_>>();
        let mut pick = random.index(weights.iter().sum());
        for (i, w) in weights.iter().enumerate() {
            if pick < *w {
                return i;
            }
            pick -= w;
        }
        0
    };
    let index = draw(&mut weekly.random, &choices);
    let first = choices.remove(index);
    let second = choices[draw(&mut weekly.random, &choices)];
    [first, second]
}

#[cfg(test)]
mod fidelity_tests {
    use super::*;
    #[test]
    fn receipt_and_choice_keep_stock_and_start_the_rescue_window_once() {
        let mut weekly = WeeklyProgress {
            locomotive_pending: true,
            offers: Some([Upgrade::Carriage, Upgrade::Tunnels]),
            ..default()
        };
        let mut fleet = Fleet::default();
        let mut network = Network::default();
        let mut tunnels = TunnelBudget::default();
        let mut interchanges = crate::game::interchanges::InterchangeStock::default();
        assert!(!weekly.choose(0, &mut fleet, &mut network, &mut tunnels, &mut interchanges));
        assert_eq!(fleet.carriages, 0);
        assert!(weekly.visible_offers().is_none());
        weekly.locomotive_pending = false;
        assert!(weekly.choose_for_city(
            0,
            &mut fleet,
            &mut network,
            &mut tunnels,
            &mut interchanges,
            crate::game::maps::CityMap::London
        ));
        assert_eq!(fleet.carriages, 1);
        assert_eq!(weekly.chosen[1], 1);
        assert_eq!(weekly.grace_remaining, 5.);
        assert!(!weekly.locomotive_pending);
        assert!(!weekly.choose(0, &mut fleet, &mut network, &mut tunnels, &mut interchanges));
        let saved = ron::to_string(&weekly).unwrap();
        let restored: WeeklyProgress = ron::from_str(&saved).unwrap();
        assert_eq!(restored.chosen, weekly.chosen);
        assert_eq!(restored.grace_remaining, 5.);
    }
}
