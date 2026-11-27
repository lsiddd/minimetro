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
    let mut base = Network::default();
    base.unlocked = observation.stock.unlocked_lines.min(7);
    let mut complete = true;
    for line in &observation.lines {
        if line.index >= base.lines.len() {
            return Err("public line index is out of range".into());
        }
        // Public line lists retain offscreen station IDs. Keep those vertices
        // for topology checks: deleting X from [A, X, B] invents an AB edge.
        // Handles without coordinates participate in structural validation,
        // while their incident edges have no public geometry estimate.
        let stops: Vec<_> = line
            .stops
            .iter()
            .map(|id| {
                let next = ids.len() as u64 + 1;
                *ids.entry(*id).or_insert_with(|| Entity::from_bits(next))
            })
            .collect();
        complete &= stops.iter().all(|stop| positions.contains_key(stop));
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
                        let (Some(start), Some(end)) = (positions.get(from), positions.get(to))
                        else {
                            return false;
                        };
                        let key = if from.to_bits() < to.to_bits() {
                            (*from, *to)
                        } else {
                            (*to, *from)
                        };
                        counted.insert(key)
                            && *crossings.entry(key).or_insert_with(|| {
                                let path = TrackPath::between(*start, *end);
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
            if action.validate_mode(observation.mode).is_err() {
                valid = false;
                break;
            }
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

    fn public_fixture(routes: &[Vec<u64>]) -> PublicObservation {
        serde_json::from_value(serde_json::json!({
            "schema_version": 2, "rules_version": crate::game::RULES_VERSION,
            "tick": 0, "elapsed_seconds": 0.,
            "score": 0, "terminal": false, "upgrade_offers": [],
            "stations": [
                {"id": 1, "x": -200., "y": -300., "shape": "Circle",
                 "queue": [], "pressure": 0., "interchange": false},
                {"id": 2, "x": -200., "y": 300., "shape": "Triangle",
                 "queue": [], "pressure": 0., "interchange": false},
                {"id": 3, "x": 200., "y": -300., "shape": "Square",
                 "queue": [], "pressure": 0., "interchange": false}
            ],
            "lines": routes.iter().enumerate().map(|(index, stops)| {
                serde_json::json!({"index": index, "stops": stops, "closed": false})
            }).collect::<Vec<_>>(),
            "trains": [], "revision": 0, "map": "Procedural", "mode": "Normal",
            "stock": {"locomotives": 0, "carriages": 0, "tunnels": 0,
                      "interchanges": 0, "unlocked_lines": routes.len()}
        }))
        .unwrap()
    }

    fn route(line: usize, stops: &[u64]) -> GameCommand {
        GameCommand::SetLine {
            line,
            stops: stops.to_vec(),
            closed: false,
        }
    }

    #[test]
    fn missing_coordinates_do_not_create_shared_connections_or_crossing_estimates() {
        let observation = public_fixture(&[
            vec![1, 99, 2],
            vec![1, 99, 2],
            vec![1, 99, 2],
            vec![1, 99, 2],
            vec![],
        ]);
        let before = observation.clone();
        let costs = public_plan_costs(
            &observation,
            &[
                ActionPlan {
                    actions: vec![GameCommand::Wait],
                },
                ActionPlan {
                    actions: vec![route(4, &[1, 2])],
                },
            ],
        )
        .unwrap();
        // X=99 is publicly named but offscreen. Neither AX nor XB has known
        // geometry; four such routes must not become four invented AB edges.
        assert!(costs.iter().all(|cost| cost.structural_valid));
        assert!(
            costs
                .iter()
                .all(|cost| !cost.complete_geometry && !cost.exact)
        );
        assert_eq!(costs[0].estimated_tunnels, 0);
        assert_eq!(costs[1].estimated_tunnels, 1);
        assert_eq!(observation, before);
    }

    #[test]
    fn incomplete_route_still_estimates_each_connection_with_known_endpoints() {
        let observation = public_fixture(&[vec![1, 2, 99]]);
        let costs = public_plan_costs(
            &observation,
            &[ActionPlan {
                actions: vec![GameCommand::Wait],
            }],
        )
        .unwrap();
        assert!(costs[0].structural_valid);
        assert!(!costs[0].complete_geometry);
        // AB remains known; BX is unknown, rather than a reason to discard AB.
        assert_eq!(costs[0].estimated_tunnels, 1);
    }

    #[test]
    fn real_four_line_sharing_still_rejects_a_fifth_despite_incomplete_geometry() {
        let observation = public_fixture(&[
            vec![1, 2],
            vec![1, 2],
            vec![1, 2],
            vec![1, 2],
            vec![1, 99, 2],
        ]);
        let costs = public_plan_costs(
            &observation,
            &[ActionPlan {
                actions: vec![route(4, &[1, 2])],
            }],
        )
        .unwrap();
        assert!(!costs[0].structural_valid);
        assert!(!costs[0].complete_geometry);
    }

    #[test]
    fn incomplete_geometry_topology_checks_follow_command_order() {
        let observation = public_fixture(&[
            vec![1, 2],
            vec![1, 2],
            vec![1, 2],
            vec![1, 2],
            vec![1, 99, 2],
        ]);
        let costs = public_plan_costs(
            &observation,
            &[
                ActionPlan {
                    actions: vec![route(0, &[]), route(4, &[1, 2])],
                },
                ActionPlan {
                    actions: vec![route(4, &[1, 2]), route(0, &[])],
                },
            ],
        )
        .unwrap();
        assert!(costs[0].structural_valid);
        assert!(!costs[1].structural_valid);
    }

    #[test]
    fn extreme_mode_preserves_offscreen_ids_in_previous_route() {
        let mut observation = public_fixture(&[vec![1, 99, 2]]);
        observation.mode = crate::game::modes::GameMode::Extreme;
        let costs = public_plan_costs(
            &observation,
            &[
                ActionPlan {
                    actions: vec![route(0, &[1, 2])],
                },
                ActionPlan {
                    actions: vec![route(0, &[1, 99, 2, 3])],
                },
            ],
        )
        .unwrap();
        assert!(!costs[0].structural_valid);
        assert!(costs[1].structural_valid);
        assert!(costs.iter().all(|cost| !cost.complete_geometry));
    }

    #[test]
    fn complete_geometry_keeps_peak_costs_and_uncertain_resource_estimates_unmasked() {
        let observation = public_fixture(&[vec![1, 2]]);
        let costs = public_plan_costs(
            &observation,
            &[
                ActionPlan {
                    actions: vec![GameCommand::Wait],
                },
                ActionPlan {
                    actions: vec![route(0, &[1, 2, 3])],
                },
                ActionPlan {
                    actions: vec![route(0, &[])],
                },
            ],
        )
        .unwrap();
        assert_eq!(
            costs
                .iter()
                .map(|cost| cost.estimated_tunnels)
                .collect::<Vec<_>>(),
            vec![1, 2, 1]
        );
        assert!(
            costs
                .iter()
                .all(|cost| cost.structural_valid && cost.complete_geometry)
        );
        assert!(
            costs
                .iter()
                .all(|cost| !cost.exact && cost.tunnel_budget == 0)
        );
    }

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
