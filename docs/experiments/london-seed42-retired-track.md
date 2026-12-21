# O que aconteceu com a linha vermelha em Londres

**Havia um erro de simulação na partida de 2.465 passageiros.** Na seed 42, o motor v4 registrou 304 embarques em ligações que já tinham saído da linha do trem. A correção faz parte das regras v5 usadas tanto pelo jogo de desktop quanto pelo treino e pela avaliação. Com os mesmos 76 pesos e sem retreino, a partida chegou a **908 passageiros em 13min05,47s**. [Vídeo da partida v5 em 8×](../../artifacts/videos/londres-seed42-regras-v5-908-8x.mp4)

| Londres Normal, seed 42, uma decisão a cada 20 ticks | Passageiros entregues | Duração simulada | Embarques em trilhos retirados |
| --- | ---: | ---: | --- |
| Partida histórica, regras v4 | 2.465 | 21min05s | 304 de 2.616, pela comparação com os pares de estações ativos |
| Experimento anterior, que só bloqueava o embarque quando as duas estações tinham saído da linha | 1.383 | 15min52,85s | Zero com as duas estações fora. As outras situações ficaram fora daquele teste. |
| Motor corrigido, regras v5 | **908** | **13min05,47s** | **Zero de 1.985**, incluindo trilhos reconstruídos entre as mesmas estações |

A política voltou a decidir a partir do que via em cada partida. A diferença de 1.557 pontos inclui os efeitos das decisões seguintes nas filas, nos trens disponíveis e no momento da derrota. A pontuação no Mini Metro+ comercial continua desconhecida.

## A evidência da partida antiga

Aos 20 minutos havia quatro trens vermelhos. Um estava no trajeto ativo, entre as estações 140 e 625. Os outros três ocupavam os pares 238–1, 186–3 e 7–69, separados da linha ativa. O primeiro vídeo mostrou todos no mesmo vermelho. O replay histórico com as cores revisadas continua mostrando a partida v4, inclusive os embarques indevidos. [Imagem do replay histórico](../../artifacts/videos/seed42-audit/20min.png)

Reexecutamos os 3.795 comandos e conferimos as observações e o resultado de cada comando. Entre os 304 embarques indevidos, 240 ocorreram onde as duas estações já tinham saído da linha e 64 ocorreram em trilhos que ainda compartilhavam pelo menos uma estação com ela. Por exemplo, no tick 4.025, um passageiro embarcou no trem vermelho no trecho 7→2 quando a linha vermelha ativa ligava 3 a 2. No tick 7.180, o trem 40 embarcou outro passageiro na estação 35, vinte ticks depois de a vermelha 35–27 ser substituída pela 7–1.

Das 1.123 ordens aceitas de alteração de trajeto, 940 substituíram todas as estações de uma linha já existente. O motor confundia a cor com a identidade da linha e incluía a viagem física antiga entre as opções de novos passageiros. Contar os desembarques fora do novo itinerário não isola o bug. Um passageiro pode chegar legitimamente ao destino na última parada do trem.

## O que o jogo original faz

Conferimos os metadados IL2CPP e as instruções arm64 do Mini Metro+ instalado, versão 1.10.0, build 94. A análise do original foi estática. Os eventos e os vídeos desta investigação foram medidos no simulador. Os [dados e identificadores da verificação](london-seed42-retired-track.json) registram os arquivos examinados.

| Situação | Comportamento identificado no executável |
| --- | --- |
| Retirar uma linha inteira | `Line.Mothball` marca a linha como retirada, devolve a cor ao estoque, muda o estado dos trilhos e cancela as reservas dos trens (`0x57ed70`, `0x57edac`, `0x57eee0`). `City.UpdateConnectivity` exclui essa linha das novas viagens (`0x558ecc–0x558ed0`). |
| Trem antigo com passageiros | `Train.ScheduleAudioEvents` seleciona todos os passageiros para desembarque na plataforma, incluindo quem ainda precisa fazer baldeação (`0x2c5b50–0x2c5b80`, `0x2c5d64`). O trem vazio pode ser liberado (`0x2c605c–0x2c60d8`). O arraste de vagão ou locomotiva de uma linha inteira retirada é interrompido em `Railcar.HandleTouchMoved` (`0x2c1f48–0x2c1f6c`). |
| Usar a mesma cor novamente | `City.GetNextFreeLineIndex` ignora a linha retirada (`0x5575a8–0x5575bc`). `Line.Start` consulta o estoque para a nova composição e marca a espera se não houver locomotiva (`0x57e3c8`, `0x57e408`, `0x57e4f8`). `Line.RemoveTrain` devolve o veículo e pode atender a uma linha em espera (`0x57b55c`, `0x57b5d4–0x57b644`). |
| Remover apenas uma ligação | `Line.MothballMiddleEdit` marca o trilho retirado com o estado 8 (`0x57d4dc–0x57d4e0`). `City.UpdateConnectivity` pula a primeira ligação física do trem quando ela está nesse estado (`0x558fd8–0x559014`). Para embarcar, a busca do passageiro exige a próxima estação e o trem correspondentes (`0x5ae3dc–0x5ae414`). |
| Desenhar de novo entre as mesmas estações | Ao confirmar a edição, `Line.CommitMiddleEdit` promove ligações pendentes para ativas (`0x57deb8–0x57dee0`). O trilho antigo já retirado conserva sua identidade. Um trem pode voltar a prestar serviço ao entrar fisicamente numa ligação ativa. |
| Aparência do trecho anterior | `Link.get_Color` em `0x589be4` escolhe a cor de retirada. `Theme.GetMothballedLineColor` em `0x577760` mistura a cor da linha com a do fundo. |

O comando `SetLine` registra a lista final de paradas, sem registrar os gestos de mouse. No simulador, substituir todas as estações de uma só vez equivale a encerrar a linha antiga e criar outra. Em uma edição parcial, o trem conserva o trilho que ocupava. Apagar esse trilho e desenhá-lo outra vez cria outra ligação, mesmo sem avançar o relógio. Essa interpretação preserva a distinção observada no executável. A equivalência de cada gesto intermediário e o [tempo exato do primeiro embarque após posicionar um trem](../adr/0004-london-train-placement.md) permanecem limitações.

## Verificação das regras v5

O motor gravou os eventos de passageiros a cada tick. Uma verificação independente reconstruiu a linha e as ligações a partir das ordens de edição aceitas. Ela conferiu a estação de origem, a ligação física e se o trem estava sendo retirado em cada embarque. Também rodamos a mesma política pela extensão Python recompilada e comparamos cada observação, plano e resultado com a execução auditada.

| Seed | Entregues | Tick final | Decisões | Embarques conferidos | Embarques inválidos |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 908 | 47.128 | 2.357 | 1.985 | 0 |
| 43 | 752 | 43.370 | 2.169 | 1.751 | 0 |

No [quadro de 1min00s do vídeo acelerado](../../artifacts/videos/seed42-audit/regras-v5/8min.png), aos oito minutos de jogo, o placar marca 399. A vermelha atende o trecho em cor forte, enquanto outro trem vermelho termina o trecho claro. Os passageiros que já estavam a bordo podem desembarcar ali.

O [episódio para o player](../../artifacts/agents/frontier/rules-v5/runs/endpoint-seed42/episodes/000000.jsonl) e o [manifesto com eventos e hashes](../../artifacts/videos/seed42-audit/regras-v5/manifesto.json) estão no workspace. Na raiz do projeto, é possível abrir o replay e repetir a auditoria dos dados gravados.

```sh
cargo run -- --replay artifacts/agents/frontier/rules-v5/runs/endpoint-seed42/episodes/000000.jsonl
python3 artifacts/videos/seed42-audit/regras-v5/verificar.py
```

A avaliação também usou o agente experimental de posicionamento de trens (arquitetura 14), desenvolvido separadamente. A reprodução por comandos gravados acima dispensa esse agente. No workspace que contém essa implementação, é possível repetir a avaliação com a [cópia dos pesos para as regras v5](../../artifacts/agents/frontier/rules-v5/runs/endpoint-seed42/policy.pt). O comando abaixo fez as duas partidas do zero e reproduziu os dois placares. Escolha um diretório novo para guardar as saídas.

```sh
uv run --no-sync minimetro-agent evaluate \
  --checkpoint artifacts/agents/frontier/rules-v5/runs/endpoint-seed42/policy.pt \
  --seeds 42:44 --decision-ticks 20 --max-ticks 1000000 \
  --run-dir artifacts/agents/verificacao-londres-v5
```

## Os comandos usados na seed 42

| Política e regras | Placar | Escolhas semanais | Maior linha desenhada | Interchanges instalados | Maior número de túneis em uso |
| --- | ---: | ---: | ---: | ---: | ---: |
| Política do vídeo, v4 com o erro de embarque | 2.465 | 9 | 2 estações | 2 | 5 |
| Mesmos pesos históricos, v5 corrigida | 908 | 5 | 2 estações | 2 | 5 |
| Política de atenção treinada com PPO, v6 | 1.432 | 7 | 5 estações | 2 | 5 |

No vídeo original, as nove escolhas renderam cinco vagões, dois pacotes de túneis e dois interchanges. Todas as 1.123 edições de linha aceitas traçaram duas estações. Na reprodução do agente de atenção, 71 edições aceitas traçaram de três a cinco estações. A linha mais longa passou pelas estações 14, 41, 30, 3 e 8. As sete escolhas renderam três vagões, um pacote de túneis, dois interchanges e uma linha. O auditor reproduziu os 1.811 embarques e as 1.432 entregas dessa partida. A comparação entre políticas inclui mudanças de pesos, de repertório, de frequência de decisão e de versão do simulador. [Comandos aceitos, hashes e auditoria](london-seed42-attention-v6/comparison.json) · [Transcrição da partida v6](london-seed42-attention-v6/42.json.gz)

Na partida v6, três estações exibiam o anel público cheio no fim (11, 41 e 290). O motor registrou a derrota na estação circular **41**, com sete passageiros à espera e capacidade para seis. Ela esteve visível nas 42 decisões dos últimos 45 segundos. Em 12 dessas decisões havia uma linha passando por ela com ao menos um trem visível nessa linha, inclusive na última decisão. O agente deu quatro ordens aceitas para colocar uma locomotiva com destino à estação 41 nesse período. O anel indicou pelo menos 80% nas últimas 13 observações, ao longo de 11,75 segundos. A aceitação de uma ordem de posicionamento não informa quantos passageiros embarcaram ali. [Diagnóstico da estação e das ordens](london-seed42-attention-v6/ending.json).

Para reproduzir a identificação pelo evento de derrota e os demais contadores do motor, use o auditor após compilar o exemplo Rust.

```sh
gzip -dc docs/experiments/london-seed42-attention-v6/42.json.gz | target/release/examples/london_audit --ending
```
