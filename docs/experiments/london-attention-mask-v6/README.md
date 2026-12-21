# Máscara de ações e desempenho em Londres

A mesma política de atenção jogou duas vezes em cada uma das 32 cidades de diagnóstico. Os arquivos de pesos têm os mesmos 63 tensores e 142.609 parâmetros. A opção `legality` filtra destinos a partir das estações visíveis, dos trilhos, da geometria conhecida do rio, do estoque de túneis e da memória de ordens recusadas. A rede continua escolhendo a ação e os seus argumentos.

| Resultado | Política original | Com máscara |
| --- | ---: | ---: |
| Média de passageiros entregues | 1.090,34 | 1.167,72 |
| Mediana de passageiros entregues | 1.121 | 1.174,5 |
| Ordens recusadas por decisão | 18,95% | 11,18% |
| Recusas por geometria ou estoque de túneis | 1.585 | 117 |
| Decisões que executaram uma ordem diferente de esperar | 80,12% | 86,40% |

O ganho médio pareado foi de 77,38 passageiros e a mediana do ganho foi de 17. A máscara melhorou 18 cidades e piorou 14. Excluindo as duas maiores melhoras, o ganho médio nas outras 30 foi de 35,97. Em 242 decisões a rede havia escolhido uma operação, linha e origem para as quais a máscara eliminou todos os destinos. O jogo avançou até a próxima decisão. O intervalo de 95% por reamostragem das cidades foi de +11,97 a +155,19 com a sequência aleatória da política fixada. [Comparação por cidade](comparison.json)

Todas as partidas começaram no início de uma cidade de Londres Normal e terminaram por superlotação. O auditor em Rust reproduziu 3.365.362 ticks e 85.701 embarques. Todos os placares coincidiram com as entregas e todos os contadores de violações físicas e de estoque foram zero. O projeto havia usado essas mesmas 32 cidades para estudar uma versão anterior da rede. A certificação oficial usa outro conjunto de cidades. [Protocolo](protocol.json) · [Auditoria completa](full-audit.json) · [Observações usadas na máscara](public-boundary.md)

O arquivo publicado com a máscara é uma cópia exata do arquivo identificado como `mask` no protocolo de origem. Para repetir a auditoria dos registros a partir da raiz do projeto, execute os dois comandos abaixo. [Política original](../../../models/london-attention-1000-v6.pt) · [Política com máscara](../../../models/london-attention-ppo120-public-mask-v6.pt)

```sh
cargo build --release -p metro-sim --example london_audit
python3 docs/experiments/london-attention-mask-v6/replay.py > /tmp/london-mask-replay.json
```
