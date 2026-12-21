# Londres Normal com atenção, PPO e decisões a cada 65 ticks

| Painel de cidades | Média anterior | Média atual | Mediana atual | Mínimo e máximo | Partidas ≥ 1.500 |
| --- | ---: | ---: | ---: | --- | ---: |
| 32 oficiais | 1.068,69 | **1.352,59** | 1.371 | 1.121 a 1.609 | 7 |
| 32 de confirmação | 1.113,25 | **1.340,81** | 1.374 | 1.064 a 1.642 | 4 |

Os mesmos pesos congelados superaram a política anterior em 31 das 32 cidades de cada painel. Todas as 64 partidas passaram de 1.000 entregas e terminaram por superlotação. A média combinada foi de 1.346,70. O auditor em Rust reproduziu 114.489 embarques e 30.827 devoluções de locomotivas em 3.686.107 ticks. Os placares coincidiram com o número de passageiros entregues, e os contadores de violações de serviço e de estoque ficaram em zero. [Comparação por painel](comparison.json) · [Placares oficiais](panel.json) · [Placares de confirmação](confirmation/panel.json)

A rede tem dois blocos de atenção, quatro cabeças por bloco e 142.609 parâmetros. Partiu de pesos aleatórios e aprendeu pelo retorno das próprias partidas com PPO. O modelo publicado usa a média dos parâmetros das atualizações 144, 152 e 160 da mesma trajetória, que até então havia percorrido 1.280 cidades de treino e 418.078 decisões. A política consulta o estado público e pode emitir uma ordem a cada 65 ticks. Durante a escolha dos destinos, uma máscara considera a geometria visível e o estoque disponível. A escolha do intervalo e da máscara ocorreu nos mapas de desenvolvimento. Em 20 cidades separadas, o ganho médio pareado foi de 94,4 entregas sobre os mesmos pesos com a configuração anterior. [Comparação controlada](../../london-attention-cadence65-v6/README.md) · [Checkpoint](../../../../models/london-attention-swa160-mask65-v6.pt)

Nas 32 partidas oficiais, a rede escolheu 207 recompensas semanais. Pegou 80 vagões, 66 pacotes de túneis, 41 interchanges e 20 linhas. Em todas as partidas usou túneis e estendeu linhas para além de duas estações. Duas edições atingiram dez paradas. Em 25 partidas instalou ao menos um interchange. Foram aceitas 833 ordens de anexar vagões, contando a reutilização dos vagões que voltaram ao estoque. A rede pode estender as linhas pelas pontas. O comando composto de colocar ou mover um trem ainda prepara um trajeto de duas estações. [Comandos executados e ofertas por cidade](controls.json)

Para reproduzir os dois resultados a partir dos registros e repetir as verificações físicas, execute os comandos na raiz do repositório.

```sh
cargo build --release -p metro-sim --example london_audit
p=docs/experiments/london-attention-cert-v6/swa160-mask65
m=models/london-attention-swa160-mask65-v6.pt
python3 scripts/score_london.py "$p" --audited-attention "$m" --auditor target/release/examples/london_audit
python3 scripts/score_london.py "$p/confirmation" --audited-attention "$m" --confirmation --auditor target/release/examples/london_audit
```
