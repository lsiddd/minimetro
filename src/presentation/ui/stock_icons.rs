//! Small vector controls for rolling stock and station integrations.
use super::UiAssets;
use crate::application::session::SessionAction;
use bevy::prelude::*;
fn rect(
    parent: &mut ChildSpawnerCommands,
    assets: &UiAssets,
    position: Vec2,
    size: Vec2,
    fill: bool,
    z: f32,
) {
    parent.spawn((
        Mesh2d(assets.square.clone()),
        MeshMaterial2d(if fill {
            assets.background.clone()
        } else {
            assets.ink.clone()
        }),
        Transform::from_xyz(position.x, position.y, z).with_scale(size.extend(1.)),
    ));
}
pub(super) fn draw(parent: &mut ChildSpawnerCommands, assets: &UiAssets, action: SessionAction) {
    parent.spawn((
        Mesh2d(assets.circle.clone()),
        MeshMaterial2d(assets.ink.clone()),
        Transform::from_xyz(0., 0., 0.1).with_scale(Vec3::new(19., 19., 1.)),
    ));
    match action {
        SessionAction::DeployTrain => {
            for (point, size) in [
                (Vec2::new(5., 1.), Vec2::new(9., 12.)),
                (Vec2::new(-4., -2.), Vec2::new(18., 8.)),
                (Vec2::new(-9., 3.), Vec2::new(4., 8.)),
                (Vec2::new(-9., 7.), Vec2::new(3., 5.)),
            ] {
                rect(parent, assets, point, size, true, 0.2);
            }
            for (point, radius) in [
                (Vec2::new(-9., 12.), 3.),
                (Vec2::new(-5., 14.), 2.7),
                (Vec2::new(-9., -7.), 3.),
                (Vec2::new(-1., -7.), 3.),
                (Vec2::new(7., -7.), 3.),
            ] {
                parent.spawn((
                    Mesh2d(assets.circle.clone()),
                    MeshMaterial2d(assets.background.clone()),
                    Transform::from_xyz(point.x, point.y, 0.2)
                        .with_scale(Vec3::new(radius, radius, 1.)),
                ));
            }
        }
        SessionAction::AttachCarriage => {
            rect(
                parent,
                assets,
                Vec2::new(0., 1.),
                Vec2::new(25., 15.),
                true,
                0.2,
            );
            for x in [-6., 6.] {
                rect(
                    parent,
                    assets,
                    Vec2::new(x, 3.),
                    Vec2::new(8., 6.),
                    false,
                    0.3,
                );
            }
            for x in [-8., 8.] {
                parent.spawn((
                    Mesh2d(assets.circle.clone()),
                    MeshMaterial2d(assets.background.clone()),
                    Transform::from_xyz(x, -7., 0.2).with_scale(Vec3::new(3., 3., 1.)),
                ));
            }
        }
        SessionAction::RecallTrain => {
            rect(
                parent,
                assets,
                Vec2::new(0., -8.),
                Vec2::new(26., 2.),
                true,
                0.2,
            );
            rect(
                parent,
                assets,
                Vec2::new(0., 3.),
                Vec2::new(2., 15.),
                true,
                0.2,
            );
            for (x, angle) in [
                (-3., -std::f32::consts::FRAC_PI_4),
                (3., std::f32::consts::FRAC_PI_4),
            ] {
                parent.spawn((
                    Mesh2d(assets.square.clone()),
                    MeshMaterial2d(assets.background.clone()),
                    Transform::from_xyz(x, -1., 0.2)
                        .with_rotation(Quat::from_rotation_z(angle))
                        .with_scale(Vec3::new(2., 9., 1.)),
                ));
            }
        }
        SessionAction::PlaceInterchange => {
            rect(
                parent,
                assets,
                Vec2::new(0., -7.),
                Vec2::new(27., 3.),
                true,
                0.2,
            );
            for x in [-9., 0., 9.] {
                rect(
                    parent,
                    assets,
                    Vec2::new(x, 0.),
                    Vec2::new(3., 14.),
                    true,
                    0.2,
                );
            }
            rect(
                parent,
                assets,
                Vec2::new(0., 7.),
                Vec2::new(27., 3.),
                true,
                0.2,
            );
            rect(
                parent,
                assets,
                Vec2::new(0., 10.),
                Vec2::new(9., 4.),
                true,
                0.2,
            );
        }
        _ => {}
    }
}
pub(super) fn hint(action: SessionAction) -> Option<&'static str> {
    match action {
        SessionAction::DeployTrain => {
            Some("Locomotiva · Arraste até uma linha ou use L para alocar")
        }
        SessionAction::AttachCarriage => Some("Vagão · Arraste até um trem ou use C para acoplar"),
        SessionAction::RecallTrain => Some("Recolher trem da linha selecionada · X"),
        SessionAction::PlaceInterchange => {
            Some("Integração · Selecione e solte sobre uma estação · I")
        }
        _ => None,
    }
}

/// The same pictograms identify stock and weekly rewards.
pub(super) fn upgrade(
    parent: &mut ChildSpawnerCommands,
    assets: &UiAssets,
    upgrade: crate::game::progression::Upgrade,
) {
    use crate::game::progression::Upgrade;
    match upgrade {
        Upgrade::Carriage => draw(parent, assets, SessionAction::AttachCarriage),
        Upgrade::Interchange => draw(parent, assets, SessionAction::PlaceInterchange),
        Upgrade::Locomotives | Upgrade::Shinkansen => {
            draw(parent, assets, SessionAction::DeployTrain)
        }
        Upgrade::Line => {
            parent.spawn((
                Mesh2d(assets.circle.clone()),
                MeshMaterial2d(assets.ink.clone()),
                Transform::from_xyz(0., 0., 0.1).with_scale(Vec3::new(19., 19., 1.)),
            ));
            for x in [-7., 7.] {
                rect(
                    parent,
                    assets,
                    Vec2::new(x, 0.),
                    Vec2::new(3., 24.),
                    true,
                    0.2,
                );
            }
            for y in [-8., 0., 8.] {
                rect(
                    parent,
                    assets,
                    Vec2::new(0., y),
                    Vec2::new(22., 3.),
                    true,
                    0.2,
                );
            }
        }
        Upgrade::Tunnels => {
            parent.spawn((
                Mesh2d(assets.circle.clone()),
                MeshMaterial2d(assets.ink.clone()),
                Transform::from_xyz(0., 0., 0.1).with_scale(Vec3::new(19., 19., 1.)),
            ));
            for (radius, material, z) in [(14., &assets.background, 0.2), (9., &assets.ink, 0.3)] {
                parent.spawn((
                    Mesh2d(assets.semicircle.clone()),
                    MeshMaterial2d(material.clone()),
                    Transform::from_xyz(0., 0., z).with_scale(Vec3::new(radius, radius, 1.)),
                ));
            }
            for x in [-11.5, 11.5] {
                rect(
                    parent,
                    assets,
                    Vec2::new(x, -5.),
                    Vec2::new(5., 12.),
                    true,
                    0.4,
                );
            }
            for index in 0..5 {
                let angle = index as f32 * std::f32::consts::PI / 4.;
                let p = Vec2::from_angle(angle) * 11.5;
                parent.spawn((
                    Mesh2d(assets.square.clone()),
                    MeshMaterial2d(assets.ink.clone()),
                    Transform::from_xyz(p.x, p.y, 0.5)
                        .with_rotation(Quat::from_rotation_z(angle))
                        .with_scale(Vec3::new(6., 1., 1.)),
                ));
            }
        }
    }
}
