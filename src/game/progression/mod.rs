//! Weekly grants and explicit upgrade choices; no rewards while time is paused.
use crate::game::{
    fleet::Fleet,
    network::{LINE_COLORS, Network},
    random::Random,
    state::{DAY_SECONDS, GameClock, GameResult, GameState, LifecycleSet},
    terrain::TunnelBudget,
};
use bevy::prelude::*;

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
            Self::Shinkansen => "Um trem com velocidade máxima duas vezes maior",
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
    #[serde(default)]
    pub pending_upgrades: Option<[Upgrade; 2]>,
    random: Random,
}
impl Default for WeeklyProgress {
    fn default() -> Self {
        Self {
            week: 1,
            offers: None,
            pending_upgrades: None,
            random: Random::default(),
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
        let Some(offers) = self.offers else {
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
        self.offers = self.pending_upgrades.take();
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
    let mut choices = vec![Upgrade::Carriage, Upgrade::Tunnels, Upgrade::Interchange];
    if network.unlocked
        < maps
            .as_ref()
            .map_or(LINE_COLORS.len(), |maps| maps.active.rules().maximum_lines)
    {
        choices.push(Upgrade::Line);
    }
    let draw = |random: &mut Random, choices: &[Upgrade]| {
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
    weekly.offers = Some([first, second]);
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

#[cfg(test)]
mod tests;
