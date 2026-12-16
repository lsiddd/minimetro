#!/bin/sh
set -eu
D=artifacts/experiments/seed42-trocas
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for mode in livre todas 1 10 100; do
    for v in 4 5; do echo "$v 42 $mode"; done
done | xargs -P 4 -n 3 .venv/bin/python "$D/experimento.py"
# Sementes vizinhas escolhidas antes da leitura dos resultados. Nenhuma seleção por placar.
for seed in 43 44 45 46 47; do
    for mode in livre todas; do for v in 4 5; do echo "$v $seed $mode"; done; done
done | xargs -P 4 -n 3 .venv/bin/python "$D/experimento.py"
# Controles locais definidos pelo tipo e horário do plano, sem seleção pelo desfecho.
for mode in controle1 controle10 controle100; do
    for v in 4 5; do echo "$v 42 $mode"; done
done | xargs -P 4 -n 3 .venv/bin/python "$D/experimento.py"
