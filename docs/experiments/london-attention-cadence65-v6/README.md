# Cadência de decisão, máscara pública e passageiros entregues

As duas políticas usam os mesmos pesos de atenção. Em 20 cidades fixadas antes da primeira partida, a política de origem entregou em média **1.232,4** passageiros. Com a máscara pública e uma oportunidade de agir a cada 65 ticks, a média chegou a **1.326,8**. A configuração de origem oferecia uma decisão a cada 100 ticks. O simulador avançou com suas regras normais entre as decisões em ambos os casos.

| Resultado nas 20 cidades | 100 ticks | 65 ticks com máscara |
| --- | ---: | ---: |
| Mediana | 1.262 | 1.308,5 |
| Partidas abaixo de 500 | 1 | 0 |

A nova configuração melhorou o placar em 15 cidades e piorou em cinco. A diferença média pareada foi de 94,4 passageiros, com mediana de 61,5 e intervalo de 95% por reamostragem das cidades de +12,35 a +192,55. A maior melhora foi de 809. Excluindo essa cidade, o ganho médio foi de 56,79. As 40 partidas terminaram por superlotação. Um auditor independente reproduziu 62.933 embarques. [Comparação por cidade](comparison.json) · [Política de origem](base/panel.json) · [Política de 65 ticks](candidate/panel.json)

O replay também mediu as entregas no tick exato em que terminou a partida mais curta de cada par. Até esse instante, a vantagem média era de 5,4 passageiros. Depois dele, a diferença média foi de mais 89,0. Assim, 94,3% do ganho líquido apareceu no tempo de jogo adicional. A configuração de 65 ticks durou em média 2.363,75 ticks a mais, e sobreviveu mais tempo em 15 das 20 cidades. [Diferenças por cidade e motivos de recusa](survival.json) · [Placares nos instantes comparáveis](scores-at-matched-ticks.json)

O treinamento partiu de pesos aleatórios. Tiramos a média dos parâmetros após 144, 152 e 160 atualizações de PPO da mesma trajetória. Seis cidades de desenvolvimento serviram para escolher entre três intervalos de decisão, com e sem máscara. Nas dez cidades de desenvolvimento restantes, a média passou de 1.255,5 para 1.329,8. As 20 cidades deste diagnóstico ficaram fora dessa escolha. A máscara e a cadência mudaram juntas neste teste. [Protocolo](protocol.json) · [Escolha no desenvolvimento](development-selection.json) · [Histórico dos pesos](../london-attention-swa160-v6.json)

Os comandos abaixo conferem os pesos congelados, as 20 seeds, os registros completos e as pontuações. Para repetir cada tick no auditor nativo, compile o exemplo Rust `london_audit` no perfil `release` e acrescente `--auditor target/release/examples/london_audit`.

```sh
d=docs/experiments/london-attention-cadence65-v6
python3 scripts/score_london.py "$d/base" --audited-attention models/london-attention-swa160-v6.pt --diagnostic-protocol "$d/protocol.json"
python3 scripts/score_london.py "$d/candidate" --audited-attention models/london-attention-swa160-mask65-v6.pt --diagnostic-protocol "$d/protocol.json"
```
