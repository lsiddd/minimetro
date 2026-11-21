//! The world is rendered separately so modal blur never softens menu text.
use crate::{game::state::GameState, presentation::scene::MapCamera};
use bevy::{
    camera::{RenderTarget, visibility::RenderLayers},
    prelude::*,
    render::render_resource::{AsBindGroup, TextureFormat},
    shader::ShaderRef,
    sprite_render::{Material2d, Material2dPlugin},
};
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
struct BackdropMaterial {
    #[texture(0)]
    #[sampler(1)]
    image: Handle<Image>,
    /// xy: one output pixel in UV; z: blur radius; w: vignette strength.
    #[uniform(2)]
    settings: Vec4,
}
impl Material2d for BackdropMaterial {
    fn fragment_shader() -> ShaderRef {
        "embedded://mini_metro/presentation/backdrop.wesl".into()
    }
}
#[derive(Component)]
struct WorldPass;
#[derive(Component)]
struct Backdrop;
#[derive(Resource)]
struct BackdropAssets {
    image: Handle<Image>,
    material: Handle<BackdropMaterial>,
    size: UVec2,
}
pub struct SceneEffectsPlugin;
impl Plugin for SceneEffectsPlugin {
    fn build(&self, app: &mut App) {
        bevy::asset::embedded_asset!(app, "backdrop.wesl");
        app.add_plugins(Material2dPlugin::<BackdropMaterial>::default())
            .add_systems(PostStartup, setup)
            .add_systems(
                PostUpdate,
                update.after(bevy::transform::TransformSystems::Propagate),
            );
    }
}
fn setup(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<BackdropMaterial>>,
) {
    let image = images.add(Image::new_target_texture(
        1280,
        800,
        TextureFormat::Rgba8Unorm,
        Some(TextureFormat::Rgba8UnormSrgb),
    ));
    let material = materials.add(BackdropMaterial {
        image: image.clone(),
        settings: Vec4::ZERO,
    });
    commands.spawn((
        Camera2d,
        Camera {
            order: -1,
            ..default()
        },
        RenderTarget::Image(image.clone().into()),
        RenderLayers::layer(0),
        WorldPass,
        Msaa::Sample4,
    ));
    commands.spawn((
        Mesh2d(meshes.add(Rectangle::new(1., 1.))),
        MeshMaterial2d(material.clone()),
        RenderLayers::layer(1),
        Backdrop,
        Transform::from_xyz(0., 0., -10.),
    ));
    commands.insert_resource(BackdropAssets {
        image,
        material,
        size: UVec2::new(1280, 800),
    });
}
type WorldCamera<'w, 's> = Single<
    'w,
    's,
    (
        &'static mut Camera,
        &'static mut Transform,
        &'static mut Projection,
    ),
    (With<WorldPass>, Without<MapCamera>, Without<Backdrop>),
>;
type BackdropTransform<'w, 's> = Single<
    'w,
    's,
    &'static mut Transform,
    (With<Backdrop>, Without<MapCamera>, Without<WorldPass>),
>;
type EffectContext<'w> = (
    ResMut<'w, Assets<Image>>,
    ResMut<'w, Assets<BackdropMaterial>>,
    Res<'w, State<GameState>>,
);
fn update(
    mut commands: Commands,
    mut resources: ResMut<BackdropAssets>,
    context: EffectContext,
    camera: Single<(Entity, &Camera, &GlobalTransform, &Projection), With<MapCamera>>,
    mut pass: WorldCamera,
    mut backdrop: BackdropTransform,
) {
    let (mut images, mut materials, state) = context;
    let (entity, camera, global, projection) = *camera;
    let Some(size) = camera.physical_viewport_size() else {
        return;
    };
    let Some(logical) = camera.logical_viewport_size() else {
        return;
    };
    if resources.size != size {
        *images.get_mut(&resources.image).unwrap() = Image::new_target_texture(
            size.x.max(1),
            size.y.max(1),
            TextureFormat::Rgba8Unorm,
            Some(TextureFormat::Rgba8UnormSrgb),
        );
        resources.size = size;
    }
    // Keep the camera used by all hit tests as the authoritative projection.
    commands.entity(entity).insert(RenderLayers::layer(1));
    pass.0.clear_color = camera.clear_color;
    *pass.1 = global.compute_transform();
    *pass.2 = projection.clone();
    let (Ok(a), Ok(b)) = (
        camera.viewport_to_world_2d(global, Vec2::ZERO),
        camera.viewport_to_world_2d(global, logical),
    ) else {
        return;
    };
    backdrop.translation = ((a + b) * 0.5).extend(-10.);
    backdrop.scale = Vec3::new(b.x - a.x, a.y - b.y, 1.);
    let modal = matches!(
        state.get(),
        GameState::Upgrade | GameState::Paused | GameState::GameOver
    );
    let mut material = materials.get_mut(&resources.material).unwrap();
    let vignette = if *state.get() == GameState::Photo {
        0.
    } else {
        1.
    };
    material.settings = Vec4::new(
        1. / size.x.max(1) as f32,
        1. / size.y.max(1) as f32,
        if modal {
            6. * size.y as f32 / 1080.
        } else {
            0.
        },
        vignette,
    );
}
