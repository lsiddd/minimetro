//! Route estimates from public geometry only; this module never receives a World.
use super::PublicObservation;
use crate::game::{
    commands::{ActionPlan, GameCommand, validate_line_edit},
    geometry::TrackPath,
    network::{Line, Network},
};
use bevy::prelude::*;
use serde::Serialize;
use std::collections::HashMap;

#[derive(Debug, Serialize)]
pub struct PublicPlanCost {
    pub structural_valid: bool,
    pub estimated_tunnels: usize,
    pub tunnel_budget: usize,
    pub complete_geometry: bool,
    // Quantized station coordinates and unobserved occupied old rails prevent
    // claiming that this estimate is the exact live tunnel validation result.
    pub exact: bool,
    pub scope: &'static str,
}

pub fn public_plan_costs(
    observation: &PublicObservation,
    plans: &[ActionPlan],
) -> Result<Vec<PublicPlanCost>, String> {
    if plans.len() > 256 || observation.stations.len() > 4096 {
        return Err("public geometry request exceeds its budget".into());
    }
    let mut ids = HashMap::new();
    let mut positions = HashMap::new();
    for (index, station) in observation.stations.iter().enumerate() {
        if !station.x.is_finite() || !station.y.is_finite() {
            return Err("public positions must be finite".into());
        }
        let entity = Entity::from_bits(index as u64 + 1);
        ids.insert(station.id, entity);
        positions.insert(entity, Vec2::new(station.x, station.y));
    }
    let mut base = Network {
        unlocked: observation.stock.unlocked_lines.min(7),
        ..default()
    };
    let mut complete = true;
    for line in &observation.lines {
        if line.index >= base.lines.len() {
            return Err("public line index is out of range".into());
        }
        let stops: Vec<_> = line
            .stops
            .iter()
            .filter_map(|id| ids.get(id).copied())
            .collect();
        complete &= stops.len() == line.stops.len();
        base.lines[line.index] = Line {
            stops,
            closed: line.closed,
        };
    }
    let terrain = observation.map.terrain();
    let tunnel_query = crate::game::terrain::TunnelQuery::new(&terrain);
    // Share the game's centerline geometry and river intersection code. Full
    // lane layouts per proposal exceed the live decision budget. These public
    // estimates deliberately omit lane offsets/old rails and are never masks.
    let mut crossings = HashMap::new();
    // Only requested edges need geometry; avoid quadratic work in station count.
    let mut estimate = |network: &Network| {
        network
            .lines
            .iter()
            .map(|line| {
                let mut counted = std::collections::HashSet::new();
                line.connections()
                    .filter(|(from, to)| {
                        let key = if from.to_bits() < to.to_bits() {
                            (*from, *to)
                        } else {
                            (*to, *from)
                        };
                        counted.insert(key)
                            && *crossings.entry(key).or_insert_with(|| {
                                let path = TrackPath::between(positions[from], positions[to]);
                                tunnel_query.needs_tunnel(&path)
                            })
                    })
                    .count()
            })
            .sum::<usize>()
    };
    let initial_cost = estimate(&base);
    let mut output = Vec::with_capacity(plans.len());
    for plan in plans {
        let mut network = base.clone();
        let mut valid = !plan.actions.is_empty() && plan.actions.len() <= 3;
        let mut peak = initial_cost;
        for action in &plan.actions {
            if let GameCommand::SetLine {
                line,
                stops,
                closed,
            } = action
            {
                let route = Line {
                    stops: stops.iter().filter_map(|id| ids.get(id).copied()).collect(),
                    closed: *closed,
                };
                if route.stops.len() != stops.len()
                    || validate_line_edit(&network, *line, &route, observation.mode).is_err()
                {
                    valid = false;
                    break;
                }
                network.lines[*line] = route;
                peak = peak.max(estimate(&network));
            }
        }
        output.push(PublicPlanCost {
            structural_valid: valid,
            estimated_tunnels: peak,
            tunnel_budget: observation.stock.tunnels,
            complete_geometry: complete,
            exact: false,
            scope: "public_centerlines_without_lane_offsets_or_occupied_old_rails",
        });
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::application::agent::Simulator;

    #[test]
    fn costs_depend_only_on_public_geometry_and_reject_two_stop_rings() {
        let mut simulator = Simulator::new(42);
        let observation = simulator.observe();
        let stops = observation
            .stations
            .iter()
            .take(2)
            .map(|s| s.id)
            .collect::<Vec<_>>();
        let plans = [
            ActionPlan {
                actions: vec![GameCommand::SetLine {
                    line: 0,
                    stops: stops.clone(),
                    closed: false,
                }],
            },
            ActionPlan {
                actions: vec![GameCommand::SetLine {
                    line: 0,
                    stops,
                    closed: true,
                }],
            },
        ];
        let costs = public_plan_costs(&observation, &plans).unwrap();
        assert!(costs[0].structural_valid);
        assert!(!costs[1].structural_valid);
        assert!(!costs[0].exact);
        assert_eq!(costs[0].tunnel_budget, observation.stock.tunnels);
    }
}
