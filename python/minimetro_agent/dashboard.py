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

from minimetro_agent.evaluation import compare_runs
from minimetro_agent.runs import read_jsonl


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default="artifacts/agents/runs")
    arguments = parser.parse_args()
    root = Path(arguments.runs_dir).resolve()
    st.set_page_config(page_title="Mini Metro · Experimentos", page_icon="🚇", layout="wide")
    st.title("Mini Metro · Experimentos")
    st.caption("Treinamento local, comparações por seed e decisões reproduzíveis")
    manifests = []
    for path in sorted(root.glob("*/manifest.json"), reverse=True):
        try:
            value = json.loads(path.read_text())
            value["directory"] = path.parent
            manifests.append(value)
        except (json.JSONDecodeError, OSError):
            continue
    st.sidebar.caption(str(root))
    if st.sidebar.button("Atualizar runs"):
        st.rerun()
    if not manifests:
        st.info("Nenhuma run encontrada. Execute um treino ou uma avaliação para começar.")
        st.code("minimetro-agent train --episodes 20\nminimetro-agent dashboard")
        return
    names = [f"{value['run_id']} · {value['kind']} · {value['status']}" for value in manifests]
    selected = st.sidebar.selectbox("Run", range(len(manifests)), format_func=lambda index: names[index])
    run = manifests[selected]
    metrics = read_jsonl(run["directory"] / "metrics.jsonl")
    learning = read_jsonl(run["directory"] / "learning.jsonl")
    first, second, third, fourth = st.columns(4)
    first.metric("Episódios", len(metrics))
    second.metric("Passageiros / episódio", f"{sum(row['score'] for row in metrics) / max(1, len(metrics)):.1f}")
    third.metric("Ticks simulados", f"{sum(row.get('ticks', 0) for row in metrics):,}")
    fourth.metric("Estado", run["status"])
    curves, decisions, comparisons, details = st.tabs(["Aprendizado", "Decisões e replay", "Comparação", "Reprodução"])
    with curves:
        if metrics:
            figure = go.Figure()
            figure.add_trace(go.Scatter(x=[row["episode"] + 1 for row in metrics],
                                        y=[row["score"] for row in metrics], name="Passageiros", mode="lines+markers"))
            figure.update_layout(xaxis_title="Episódio", yaxis_title="Passageiros entregues", height=330)
            st.plotly_chart(figure, width="stretch")
            latency = go.Figure()
            latency.add_trace(go.Scatter(x=[row["episode"] + 1 for row in metrics],
                                         y=[row.get("decision_ms_p95", 0) for row in metrics], name="Decisão p95"))
            latency.update_layout(xaxis_title="Episódio", yaxis_title="Milissegundos", height=260)
            st.plotly_chart(latency, width="stretch")
        else:
            st.info("A coleta ainda não concluiu um episódio.")
        if learning:
            st.dataframe([{key: value for key, value in row.items() if key != "value_calibration"}
                          for row in learning], width="stretch")
        st.caption("Uma curva de treino isolada não comprova melhora. Use avaliação sem busca e sementes novas, "
                   "depois compare planejadores com o mesmo orçamento.")
    with decisions:
        episodes = sorted((run["directory"] / "episodes").glob("*.jsonl"))
        if episodes:
            episode = st.selectbox("Episódio", episodes, format_func=lambda path: path.stem)
            rows = read_jsonl(episode)
            records = [row for row in rows if row.get("type") == "decision"]
            if records:
                index = st.slider("Decisão", 0, len(records) - 1, 0) if len(records) > 1 else 0
                row = records[index]
                st.plotly_chart(network_figure(row.get("observation", {})), width="stretch")
                left, right = st.columns(2)
                left.json(row["plan"])
                right.json(row.get("diagnostics", {}))
            command = f"{shlex.quote(sys.executable)} -m minimetro_agent replay {shlex.quote(str(episode))}"
            st.code(command, language="bash")
            if st.button("Assistir no jogo", type="primary"):
                subprocess.Popen([sys.executable, "-m", "minimetro_agent", "replay", str(episode)])
                st.success("Replay solicitado ao jogo.")
        else:
            st.info("Nenhum episódio registrado nesta run.")
    with comparisons:
        evaluations = [value for value in manifests if value["kind"] == "evaluate"]
        if len(evaluations) < 2:
            st.info("Crie pelo menos duas avaliações com as mesmas seeds para comparar.")
        else:
            first_index = st.selectbox("Referência", range(len(evaluations)),
                                       format_func=lambda index: evaluations[index]["run_id"])
            second_index = st.selectbox("Candidata", range(len(evaluations)), index=1,
                                        format_func=lambda index: evaluations[index]["run_id"])
            report = compare_runs(evaluations[first_index]["directory"], evaluations[second_index]["directory"])
            st.metric("Diferença média de passageiros", f"{report.get('mean_score_difference', 0):+.1f}")
            conclusion = {"improved": "Melhora detectada nesta comparação", "regressed": "Piora detectada",
                          "inconclusive": "Resultado inconclusivo"}[report["conclusion"]]
            st.info(conclusion)
            st.json(report)
    with details:
        st.json({key: str(value) if isinstance(value, Path) else value for key, value in run.items()})
        st.caption("Os cenários contrafactuais são hipóteses aproximadas a partir de informações públicas. "
                   "O calendário e os sorteios privados da partida real não entram no planejador.")


if __name__ == "__main__":
    main()
