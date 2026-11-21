//! Lifecycle state, simulation clock and sustained station overload.
use crate::game::{
    passengers::{PassengerService, PassengerStats, StationQueue},
    simulation::{RailLeg, Train},
    stations::Station,
};
use bevy::{ecs::system::SystemParam, prelude::*};

pub const DAY_SECONDS: f64 = 20.0;
/// The sector fills before the final, invisible rescue window expires.
/// Historical developer reference: Steam discussion 35221584552224188 (2014).
pub const OVERCROWDING_SECONDS: f32 = 45.0;
pub const OVERCROWDING_GRACE_SECONDS: f32 = 2.0;
pub const OVERCROWDING_DEFEAT_SECONDS: f32 = OVERCROWDING_SECONDS + OVERCROWDING_GRACE_SECONDS;
pub const DAYS: [&str; 7] = ["SEG", "TER", "QUA", "QUI", "SEX", "SÁB", "DOM"];

#[derive(States, Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GameState {
    #[default]
    Menu,
    Playing,
    Paused,
    GameOver,
    Upgrade,
    Guide,
    Statistics,
    Photo,
}

/// State used to authorize commands before Bevy commits the frame's transition.
/// Simulation and rendering still use `State<GameState>` and its normal schedules.
pub fn command_state(current: &State<GameState>, next: &NextState<GameState>) -> GameState {
    match next {
        NextState::Pending(state) | NextState::PendingIfDifferent(state) => *state,
        NextState::Unchanged => *current.get(),
    }
}

#[derive(SystemParam)]
pub struct CommandState<'w> {
    current: Res<'w, State<GameState>>,
    next: Res<'w, NextState<GameState>>,
}
impl CommandState<'_> {
    pub fn get(&self) -> &GameState {
        match &*self.next {
            NextState::Pending(state) | NextState::PendingIfDifferent(state) => state,
            NextState::Unchanged => self.current.get(),
        }
    }
}

#[derive(Resource, Default, Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GameClock {
    /// Canonical simulation seconds. RON keeps the existing numeric field so
    /// legacy f32 saves load without a migration or loss of stored progress.
    pub elapsed: f64,
}
impl GameClock {
    pub fn day(&self) -> u32 {
        (self.elapsed / DAY_SECONDS) as u32 + 1
    }
    pub fn weekday(&self) -> &'static str {
        DAYS[((self.day() - 1) % 7) as usize]
    }
    pub fn time_label(&self) -> String {
        let minute = ((self.elapsed % DAY_SECONDS) / DAY_SECONDS * 1440.0) as u32;
        format!("{}  {:02}:{:02}", self.weekday(), minute / 60, minute % 60)
    }
}
#[derive(Component, Default, Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Overcrowding {
    pub seconds: f32,
}
impl Overcrowding {
    pub fn fraction(&self) -> f32 {
        (self.seconds / OVERCROWDING_SECONDS).clamp(0.0, 1.0)
    }
}

#[derive(Resource, Default, Debug)]
pub struct GameResult {
    pub station: Option<Entity>,
    pub delivered: u64,
    pub days: u32,
}
impl GameResult {
    /// A modal opened after the fixed tick must preserve a defeat whose state
    /// transition will only be applied on the following frame.
    pub fn return_state(&self, current: GameState) -> GameState {
        if self.station.is_some() && matches!(current, GameState::Playing | GameState::Paused) {
            GameState::GameOver
        } else {
            current
        }
    }
}

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LifecycleSet;

pub fn simulation_running(
    state: Option<Res<State<GameState>>>,
    weekly: Option<Res<crate::game::progression::WeeklyProgress>>,
    result: Option<Res<GameResult>>,
) -> bool {
    state.is_some_and(|s| *s.get() == GameState::Playing)
        && weekly.is_none_or(|w| w.offers.is_none())
        && result.is_none_or(|r| r.station.is_none())
}

pub struct GameStatePlugin;
impl Plugin for GameStatePlugin {
    fn build(&self, app: &mut App) {
        crate::game::modes::register(app);
        app.init_state::<GameState>()
            .init_resource::<GameClock>()
            .init_resource::<GameResult>()
            .add_systems(
                FixedUpdate,
                (tick_clock, update_overcrowding)
                    .chain()
                    .in_set(LifecycleSet)
                    .after(PassengerService)
                    .run_if(simulation_running),
            );
    }
}
pub(crate) fn tick_clock(
    time: Res<Time<Fixed>>,
    mut clock: ResMut<GameClock>,
    weekly: Option<ResMut<crate::game::progression::WeeklyProgress>>,
) {
    clock.elapsed += time.delta_secs_f64();
    if let Some(mut weekly) = weekly
        && weekly.grace_remaining > 0.
    {
        weekly.grace_remaining = (weekly.grace_remaining - time.delta_secs()).max(0.);
    }
}
type OvercrowdingContext<'w> = (
    Res<'w, Time<Fixed>>,
    Res<'w, GameClock>,
    Res<'w, crate::game::modes::ModeSelection>,
    Option<Res<'w, crate::game::progression::WeeklyProgress>>,
);
fn update_overcrowding(
    context: OvercrowdingContext,
    stats: Option<Res<PassengerStats>>,
    mut result: ResMut<GameResult>,
    mut next: ResMut<NextState<GameState>>,
    mut stations: Query<(Entity, &Station, &StationQueue, &mut Overcrowding)>,
    trains: Query<(&Train, &RailLeg, &crate::game::passengers::PassengerStop)>,
) {
    let (time, clock, mode, weekly) = context;
    if matches!(
        mode.active,
        crate::game::modes::GameMode::Endless | crate::game::modes::GameMode::Creative
    ) {
        for (_, _, _, mut pressure) in &mut stations {
            if pressure.seconds != 0.0 {
                pressure.seconds = 0.0;
            }
        }
        return;
    }
    if result.station.is_some() {
        return;
    }
    let mut defeated: Option<(Entity, Vec2)> = None;
    for (entity, station, queue, mut pressure) in &mut stations {
        let dwelling = trains.iter().any(|(t, l, stop)| {
            stop.relieving_queue()
                && t.dwell > 0.0
                && ((t.distance < 0.001 && l.from == entity)
                    || (t.distance >= l.path.length() && l.to == entity))
        });
        let change = if !queue.overcrowded() {
            -time.delta_secs()
        } else if dwelling {
            0.0
        } else {
            time.delta_secs()
        };
        let seconds = (pressure.seconds + change).clamp(0.0, OVERCROWDING_DEFEAT_SECONDS);
        if seconds != pressure.seconds {
            pressure.seconds = seconds;
        }
        if seconds >= OVERCROWDING_DEFEAT_SECONDS
            && weekly.as_ref().is_none_or(|w| w.grace_remaining <= 0.)
        {
            // Update every station in this tick, including the defeat tick.
            // Archetype iteration order can change after restoring a save.
            let precedes = |point: Vec2| {
                station
                    .position
                    .x
                    .total_cmp(&point.x)
                    .then(station.position.y.total_cmp(&point.y))
                    .is_lt()
            };
            if defeated.is_none_or(|(_, point)| precedes(point)) {
                defeated = Some((entity, station.position));
            }
        }
    }
    if let Some((entity, _)) = defeated {
        *result = GameResult {
            station: Some(entity),
            delivered: stats.as_ref().map_or(0, |s| s.delivered),
            days: clock.day(),
        };
        next.set(GameState::GameOver);
    }
}

#[derive(Resource, Default)]
pub struct SessionStatus {
    pub started: bool,
}
