"""Read local artifacts only; launching replay is an explicit UI action."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

import plotly.graph_objects as go
import streamlit as st



def network_figure(observation):
    figure = go.Figure()
    stations = {value["id"]: value for value in observation.get("stations", [])}
    colors = ["#e24338", "#eab92b", "#3294c7", "#35a17c", "#a37abc", "#e77b39", "#8c9295"]
    for line in observation.get("lines", []):
        stops = list(line.get("stops", []))
        if line.get("closed") and stops:
            stops.append(stops[0])
        route = [stations[stop] for stop in stops if stop in stations]
        figure.add_trace(go.Scatter(x=[value["x"] for value in route], y=[value["y"] for value in route],
                                    mode="lines", line={"color": colors[line["index"] % len(colors)], "width": 4},
                                    name=f"Linha {line['index'] + 1}"))
    values = list(stations.values())
    figure.add_trace(go.Scatter(x=[value["x"] for value in values], y=[value["y"] for value in values],
                                mode="markers+text", text=[str(len(value.get("queue", []))) for value in values],
                                textposition="top center", marker={"size": 13, "color": "#f4efe7",
                                "line": {"color": "#242931", "width": 2}}, name="Estações / fila",
                                customdata=[value.get("shape") for value in values],
                                hovertemplate="%{customdata}<br>Fila: %{text}<extra></extra>"))
    figure.update_layout(height=420, margin={"l": 15, "r": 15, "t": 20, "b": 15},
                         xaxis={"visible": False}, yaxis={"visible": False, "scaleanchor": "x"},
                         paper_bgcolor="#faf8f4", plot_bgcolor="#faf8f4", legend={"orientation": "h"})
    return figure



METRIC_LIMIT = 1000
LEARNING_LIMIT = 200
DECISION_LIMIT = 200
TAIL_BYTES = 4 * 1024 * 1024


def read_jsonl_tail(path, *, limit=METRIC_LIMIT, max_bytes=TAIL_BYTES):
    """Read a bounded suffix, tolerating retention races and a partial last row."""
    try:
        with Path(path).open("rb") as file:
            size = file.seek(0, 2)
            start = max(0, size - max_bytes)
            file.seek(start)
            source = file.read(max_bytes)
    except OSError:
        return [], False
    if start:
        # The first bytes may start inside either JSON or a UTF-8 character.
        source = source.partition(b"\n")[2]
    records = []
    for line in reversed(source.splitlines()):
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if isinstance(row, dict):
            records.append(row)
            if len(records) > limit:
                break
    return list(reversed(records[:limit])), start > 0 or len(records) > limit


def file_signature(path):
    try:
        stat = Path(path).stat()
        return stat.st_ino, stat.st_size, stat.st_mtime_ns
    except OSError:
        return None


@st.cache_data(max_entries=8, ttl=30, show_spinner=False)
def _cached_tail(path, signature, limit, max_bytes):
    return read_jsonl_tail(path, limit=limit, max_bytes=max_bytes)


def recent_rows(path, limit):
    return _cached_tail(str(path), file_signature(path), limit, TAIL_BYTES)


def read_json(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def manifests_in(root):
    manifests = []
    for path in sorted(root.glob("*/manifest.json"), reverse=True):
        value = read_json(path)
        if value:
            value.setdefault("run_id", path.parent.name)
            value.setdefault("kind", "unknown")
            value.setdefault("status", "unknown")
            value["directory"] = path.parent
            manifests.append(value)
    return manifests


def completed_episodes(run, progress, metrics):
    for value in (progress.get("completed_episodes"), run.get("completed_episodes")):
        if isinstance(value, int) and value >= 0:
            return value
    return max((int(row.get("episode", -1)) + 1 for row in metrics), default=0)


def state_label(run, progress):
    status = run.get("status", "unknown")
    if status in {"running", "stopping"} and (
        progress.get("stop_requested") or progress.get("phase") == "stopping" or status == "stopping"
    ):
        return "Parando com segurança"
    if status == "interrupted" and run.get("graceful_stop"):
        return "Interrompido com checkpoint"
    return {"running": "Em execução", "completed": "Concluído", "interrupted": "Interrompido",
            "stopped": "Parado", "failed": "Falhou"}.get(status, str(status))


def preserve_selection(key, options, *, latest=False):
    previous = st.session_state.get(key)
    removed = previous is not None and previous not in options
    if previous not in options:
        st.session_state[key] = options[-1] if latest else options[0]
    return removed


def draw_curves(metrics, learning, validation=()):
    if metrics:
        figure = go.Figure()
        figure.add_trace(go.Scatter(x=[row.get("episode", index) + 1 for index, row in enumerate(metrics)],
                                   y=[row.get("score", 0) for row in metrics], name="Passageiros", mode="lines",
                                   line={"width": 1, "color": "#a8bfdb"}))
        window = 20
        scores = [row.get("score", 0) for row in metrics]
        figure.add_trace(go.Scatter(x=[row.get("episode", index) + 1 for index, row in enumerate(metrics)],
                                   y=[sum(scores[max(0, i - window + 1):i + 1]) / min(i + 1, window)
                                      for i in range(len(scores))],
                                   name="Média móvel (20 episódios)", line={"width": 3}))
        evaluated = [row for row in validation if row.get("mean_score") is not None]
        if evaluated:
            figure.add_trace(go.Scatter(x=[row["episode"] + 1 for row in evaluated],
                                       y=[row["mean_score"] for row in evaluated],
                                       error_y={"type": "data", "array": [row["score_std"] for row in evaluated]},
                                       name="Avaliação nas mesmas seeds (média ± desvio)", mode="lines+markers"))
        figure.update_layout(xaxis_title="Episódio", yaxis_title="Passageiros entregues", height=330,
                             uirevision="learning")
        st.plotly_chart(figure, width="stretch", key="score_curve")
        latency = go.Figure()
        latency.add_trace(go.Scatter(x=[row.get("episode", index) + 1 for index, row in enumerate(metrics)],
                                    y=[row.get("decision_ms_p95", 0) for row in metrics], name="Decisão p95"))
        latency.update_layout(xaxis_title="Episódio", yaxis_title="Milissegundos", height=260,
                              uirevision="latency")
        st.plotly_chart(latency, width="stretch", key="latency_curve")
    else:
        st.info("A coleta ainda não concluiu um episódio. O progresso aparece acima durante a partida.")
    if learning:
        st.dataframe([{key: value for key, value in row.items() if key != "value_calibration"}
                      for row in learning], width="stretch")
    st.caption("Uma curva de treino isolada não comprova melhora. Use avaliação sem busca e sementes novas, "
               "depois compare planejadores com o mesmo orçamento.")


def draw_decisions(run):
    episodes = sorted((run["directory"] / "episodes").glob("*.jsonl"),
                      key=lambda path: (not path.stem.isdigit(), int(path.stem) if path.stem.isdigit() else path.stem))
    if not episodes:
        st.info("Nenhum episódio registrado nesta run.")
        return
    paths = [str(path) for path in episodes]
    key = f"episode:{run['directory']}"
    follow = st.toggle("Seguir episódio mais recente", value=False, key=f"follow_episode:{run['directory']}")
    removed = preserve_selection(key, paths, latest=True)
    if follow:
        st.session_state[key] = paths[-1]
    selected = st.selectbox("Episódio", paths, key=key,
                            format_func=lambda path: Path(path).stem, disabled=follow)
    if removed:
        st.info("O episódio selecionado saiu da retenção; exibindo o mais recente disponível.")
    episode = Path(selected)
    rows, clipped = recent_rows(episode, DECISION_LIMIT)
    records = [row for row in rows if row.get("type") == "decision"]
    if records:
        # Tick labels remain stable as the live suffix grows. Multiple records at
        # one tick are selectable independently through a content-based identity.
        import hashlib
        choices = {}
        for row in records:
            digest = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()[:12]
            choices[f"{row.get('tick', 0)}:{digest}"] = row
        identifiers = list(choices)
        decision_key = f"decision:{selected}"
        follow_decision = st.toggle("Seguir decisão mais recente", value=True,
                                    key=f"follow_decision:{selected}")
        preserve_selection(decision_key, identifiers, latest=True)
        if follow_decision:
            st.session_state[decision_key] = identifiers[-1]
        decision = st.select_slider("Decisão (tick)", identifiers, key=decision_key,
                                    format_func=lambda identifier: str(choices[identifier].get("tick", 0)),
                                    disabled=follow_decision) if len(identifiers) > 1 else identifiers[0]
        row = choices[decision]
        figure = network_figure(row.get("observation", {}))
        figure.update_layout(uirevision=selected)
        st.plotly_chart(figure, width="stretch", key="network_preview")
        left, right = st.columns(2)
        left.json(row.get("plan", {"actions": []}))
        right.json(row.get("diagnostics", {}))
        st.caption(f"{len(records)} decisões recentes disponíveis nesta prévia. "
                   "O replay usa o episódio completo." if clipped else f"{len(records)} decisões registradas neste episódio.")
    else:
        st.info("Aguardando a primeira decisão deste episódio.")
    command = f"{shlex.quote(sys.executable)} -m minimetro_agent replay {shlex.quote(str(episode))}"
    st.code(command, language="bash")
    if st.button("Assistir no jogo", type="primary"):
        if not episode.is_file():
            st.warning("Este episódio foi removido pela retenção. Selecione outro episódio.")
        else:
            subprocess.Popen([sys.executable, "-m", "minimetro_agent", "replay", str(episode)])
            st.success("Replay solicitado ao jogo.")


@st.cache_data(max_entries=16, ttl=30, show_spinner=False)
def cached_comparison(first, second, signatures):
    from minimetro_agent.evaluation import compare_runs
    return compare_runs(first, second)


def draw_comparison(manifests):
    evaluations = {str(value["directory"]): value for value in manifests if value["kind"] == "evaluate"}
    if len(evaluations) < 2:
        st.info("Crie pelo menos duas avaliações com as mesmas seeds para comparar.")
        return
    options = list(evaluations)
    preserve_selection("comparison_reference", options)
    if st.session_state.get("comparison_candidate") not in options:
        st.session_state["comparison_candidate"] = options[1]
    first = st.selectbox("Referência", options, key="comparison_reference",
                         format_func=lambda path: evaluations[path]["run_id"])
    second = st.selectbox("Candidata", options, key="comparison_candidate",
                          format_func=lambda path: evaluations[path]["run_id"])
    signatures = tuple(file_signature(Path(path) / filename)
                       for path in (first, second) for filename in ("manifest.json", "metrics.jsonl"))
    try:
        report = cached_comparison(first, second, signatures)
    except (OSError, ValueError, KeyError) as error:
        st.warning(f"A comparação ainda não está disponível: {error}")
        return
    st.metric("Diferença média de passageiros", f"{report.get('mean_score_difference') or 0:+.1f}")
    conclusion = {"improved": "Melhora detectada nesta comparação", "regressed": "Piora detectada",
                  "inconclusive": "Resultado inconclusivo"}.get(report.get("conclusion"), "Resultado indisponível")
    st.info(conclusion)
    st.json(report)


def render_dashboard(root):
    manifests = manifests_in(root)
    if not manifests:
        st.info("Nenhuma run encontrada. O painel vai acompanhar novas runs neste diretório.")
        st.code("minimetro-agent train --episodes 20")
        return
    by_path = {str(value["directory"]): value for value in manifests}
    hint = st.query_params.get("run")
    if hint and st.session_state.get("dashboard_run_hint_applied") != hint:
        match = next((path for path in by_path if Path(path).name == hint), None)
        if match is not None:
            # The launcher may open the browser before the atomic manifest is
            # published. Keep an unmatched hint pending across timed refreshes.
            st.session_state["dashboard_run"] = match
            st.session_state["dashboard_run_hint_applied"] = hint
    preserve_selection("dashboard_run", list(by_path))
    selected = st.sidebar.selectbox("Run", list(by_path), key="dashboard_run",
                                    format_func=lambda path: f"{by_path[path]['run_id']} · {by_path[path]['kind']}")
    run = by_path[selected]
    progress = read_json(run["directory"] / "progress.json")
    metrics, clipped = recent_rows(run["directory"] / "metrics.jsonl", METRIC_LIMIT)
    config = run.get("config") or {}
    continuous = bool(config.get("forever") or progress.get("forever"))
    st.subheader(run["run_id"])
    st.caption("Treino contínuo · sem limite de episódios" if continuous else "Execução com limite de episódios")
    first, second, third, fourth = st.columns(4)
    first.metric("Episódios concluídos", completed_episodes(run, progress, metrics))
    second.metric("Passageiros / episódio (recentes)",
                  f"{sum(row.get('score', 0) for row in metrics) / max(1, len(metrics)):.1f}")
    third.metric("Ticks simulados (recentes)", f"{sum(row.get('ticks', 0) for row in metrics):,}")
    fourth.metric("Estado", state_label(run, progress))
    phase = {"collecting": "Coletando partidas", "optimizing": "Atualizando o modelo", "validating": "Avaliando o modelo",
             "checkpointing": "Gravando checkpoint", "stopping": "Finalizando o trabalho em andamento",
             "stopped": "Parada concluída", "completed": "Treino concluído", "failed": "Treino falhou"}.get(progress.get("phase"))
    current = progress.get("current_episodes") or []
    if isinstance(current, int):
        current = [current]
    if phase:
        st.caption(phase + (" · Episódios em andamento: " + ", ".join(str(int(episode) + 1) for episode in current)
                            if current else ""))
    if progress.get("updated_at"):
        st.caption(f"Último progresso salvo: {progress['updated_at']}")
    if clipped:
        st.caption(f"Exibindo os últimos {len(metrics)} episódios; os arquivos preservam o histórico completo.")
    view = st.radio("Visualização", ["Aprendizado", "Decisões e replay", "Comparação", "Reprodução"],
                    horizontal=True, key="dashboard_view")
    if view == "Aprendizado":
        learning, learning_clipped = recent_rows(run["directory"] / "learning.jsonl", LEARNING_LIMIT)
        validation, _ = recent_rows(run["directory"] / "validation.jsonl", LEARNING_LIMIT)
        best = run.get("best_validation")
        if best:
            st.caption(f"Melhor avaliação: {best['mean_score']:.1f} passageiros/partida · "
                       f"episódio {best['completed_episodes']} · modelo preservado em best.pt")
        draw_curves(metrics, learning, validation)
        if learning_clipped:
            st.caption(f"Tabela limitada às últimas {len(learning)} atualizações do modelo.")
    elif view == "Decisões e replay":
        draw_decisions(run)
    elif view == "Comparação":
        draw_comparison(manifests)
    else:
        st.json({key: str(value) if isinstance(value, Path) else value for key, value in run.items()})
        if progress:
            st.json(progress)
        st.caption("Os cenários contrafactuais são hipóteses aproximadas a partir de informações públicas. "
                   "O calendário e os sorteios privados da partida real não entram no planejador.")


def main(runs_dir=None):
    if runs_dir is None:
        parser = argparse.ArgumentParser()
        parser.add_argument("--runs-dir", default="artifacts/agents/runs")
        runs_dir = parser.parse_args().runs_dir
    root = Path(runs_dir).resolve()
    st.set_page_config(page_title="Mini Metro · Experimentos", page_icon="🚇", layout="wide")
    st.title("Mini Metro · Experimentos")
    st.caption("Treinamento local, comparações por seed e decisões reproduzíveis")
    st.sidebar.caption(str(root))
    auto_refresh = st.sidebar.toggle("Atualização automática (2 s)", value=True, key="dashboard_auto_refresh")
    # A button interaction already requests one full rerun. No rerun loop or
    # background polling thread is needed; Streamlit schedules the fragment.
    st.sidebar.button("Atualizar agora", key="dashboard_refresh")
    st.fragment(run_every=2 if auto_refresh else None)(render_dashboard)(root)


if __name__ == "__main__":
    main()
