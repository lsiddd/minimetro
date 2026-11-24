from pathlib import Path

from minimetro_agent import cli


def test_installed_replay_passes_episode_to_desktop(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "__file__", str(tmp_path / "site-packages/minimetro_agent/cli.py"))
    monkeypatch.setenv("PATH", str(tmp_path))
    episode = tmp_path / "recorded episode.jsonl"
    episode.write_text('{"type":"episode"}\n')
    assert cli.main(["replay", str(episode)]) == 1
    assert "mini-metro desktop executable on PATH" in capsys.readouterr().err

    binary = tmp_path / "mini-metro"
    binary.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$0.args"\nexit 7\n')
    binary.chmod(0o755)
    assert cli.main(["replay", str(episode)]) == 7
    assert Path(f"{binary}.args").read_text().splitlines() == ["--replay", str(episode.resolve())]
