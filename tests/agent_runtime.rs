use bevy::{prelude::*, time::TimeUpdateStrategy};
use mini_metro::{
    application::{agent_runtime::AgentStatus, session::SessionAction},
    game::state::{GameClock, GameState},
    platform::agent::{AgentConfig, AgentPlugin},
};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[test]
fn an_absent_agent_socket_does_not_stop_the_game_clock() {
    let mut app = mini_metro::build_seeded_headless_app(42);
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO));
    app.update();
    app.world_mut().write_message(SessionAction::NewGame);
    app.update();
    app.update();
    let socket = std::env::temp_dir().join(format!(
        "minimetro-missing-agent-{}-{}.sock",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
    ));
    assert!(!socket.exists());
    app.add_plugins(AgentPlugin(AgentConfig::at(socket)));
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_nanos(
        16_666_667,
    )));
    for _ in 0..120 {
        app.update();
    }
    assert!(app.world().resource::<GameClock>().elapsed > 1.9);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Playing
    );
    assert!(app.world().resource::<AgentStatus>().available);
    assert_eq!(app.world().resource::<AgentStatus>().decisions, 0);
}

#[cfg(unix)]
#[test]
fn a_connected_agent_waiting_to_reply_does_not_stop_fixed_ticks() {
    use std::{io::Read, os::unix::net::UnixListener, sync::mpsc};
    let socket = std::env::temp_dir().join(format!(
        "minimetro-slow-agent-{}-{}.sock",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
    ));
    let listener = UnixListener::bind(&socket).unwrap();
    let (connected_tx, connected_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut header = [0; 4];
        stream.read_exact(&mut header).unwrap();
        let mut body = vec![0; u32::from_be_bytes(header) as usize];
        stream.read_exact(&mut body).unwrap();
        connected_tx.send(()).unwrap();
        // A channel gate models an arbitrarily slow service without a sleep or
        // a test depending on whether a 200 ms network timeout has elapsed.
        release_rx.recv().unwrap();
    });
    let mut app = mini_metro::build_seeded_headless_app(42);
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO));
    app.update();
    app.world_mut().write_message(SessionAction::NewGame);
    app.update();
    app.update();
    let mut config = AgentConfig::at(&socket);
    config.budget = Duration::from_secs(60);
    config.observation_period = Duration::ZERO;
    app.add_plugins(AgentPlugin(config));
    app.update();
    connected_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_nanos(
        16_666_667,
    )));
    for _ in 0..120 {
        app.update();
    }
    assert!(app.world().resource::<GameClock>().elapsed > 1.9);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Playing
    );
    assert_eq!(app.world().resource::<AgentStatus>().decisions, 0);
    release_tx.send(()).unwrap();
    worker.join().unwrap();
    drop(app);
    std::fs::remove_file(socket).unwrap();
}
