# Teste de uma política que escolhe um comando por decisão

No simulador de Londres Normal com as regras v6, abrir uma linha livre envia apenas `set_line`. O próprio jogo aloca uma locomotiva disponível ou deixa a linha aguardando. Para colocar um segundo trem ou mover um trem existente, a política escolhe uma ligação da rota em uso. Os dois comandos de frota preservam toda a lista de estações.

## Controles públicos

| Decisão | Como a política a expressa |
| --- | --- |
| Abrir ou retirar uma linha | Desenha duas estações em uma cor disponível ou esvazia uma rota existente. Uma retirada seguida de nova abertura ocupa duas decisões. |
| Editar uma linha | Estende qualquer ponta de uma linha aberta, insere uma estação entre duas paradas consecutivas ou remove uma parada. Num anel também pode inserir entre a última e a primeira estação. |
| Abrir ou fechar um anel | Mantém a sequência de paradas. Com duas paradas, a rota só pode ser aberta. |
| Colocar ou mover uma locomotiva | Escolhe um segmento existente, uma orientação e, para a movimentação, o veículo de origem. Nas duas operações, a fração de soltura é fixa em `1.0`, na estação de destino. |
| Recolher uma locomotiva ou anexar um vagão do estoque | Escolhe a linha. A API do jogo determina o veículo elegível. |
| Remanejar um vagão | Escolhe o trem doador, o trem receptor e o índice de um vagão que o doador possui. A locomotiva tem índice zero e não participa dessa escolha. |
| Outras ações | Esperar, instalar uma estação de integração ou escolher uma recompensa semanal. |

O jogador pode soltar um trem em posições intermediárias de um segmento no motor. O ator cobre o tipo de comando, os segmentos e suas duas orientações. Não aprende essa coordenada contínua.

O ator recebe estações, filas visíveis, linhas, trens, estoque, ofertas e o histórico de suas próprias ordens. Conserva uma lista de combinações de operandos possíveis para a observação. A distribuição escolhe sucessivamente a operação e os operandos correspondentes, como o vagão entre os que o trem selecionado possui. A coleta e o cálculo da probabilidade de uma ação armazenada para PPO usam a mesma lista.

As reservas pendentes e a condição interna de retirada do veículo não fazem parte da observação pública v6. Uma ordem de frota ainda pode receber uma recusa do motor. O argumento de política `--legality` permite consultar a estimativa pública de geometria para alterações de rota, inclusive a ocupação estimada de túneis. O motor do jogo valida os comandos sob as mesmas regras em ambas as configurações. Este teste usou o decodificador sem essa prévia, com o retorno de aceitação ou recusa de cada comando.

## Inicialização e integração

O construtor é `LondonControlAttention`. Ele usa o codificador de entidades e os ponteiros da política treinada por reforço. `transfer_parent` aceita os pesos de oito famílias do ator espacial ou os de treze famílias de seu editor de linhas. As operações derivadas da mesma saída herdam sua projeção e dividem por igual a massa inicial dessa saída antes da aplicação das máscaras de disponibilidade. As novas projeções que escolhem um vagão começam com a inicialização do PyTorch. Ao importar um pai espacial, a contribuição inicial da atenção sobre segmentos é zero.

O parâmetro `--controls` do treinador e o carregador de checkpoints reconhecem essa arquitetura. O formato preserva seis operandos por decisão e seis amostras uniformes por intervalo na avaliação a temperatura positiva. Os números 13 a 26 identificam as operações de `Control` no roteador de planos. Os pesos e o placar para ações compostas da linhagem anterior não garantem o mesmo desempenho com o novo repertório.

## Verificação com um passo de PPO

O [resumo versionado](london-independent-controls-v6.json) preserva as medições e os hashes dos registros locais. O [protocolo](../../artifacts/agents/londres-fiel/attention-controls-smoke/protocol.json) usou o checkpoint espacial u144 de SHA-256 `e4ec963e525eaa3982dbd8e5232806b0568a73546feb2475d77e6d7e0f25aa21`, duas cidades de treino, dois mapas fixos de desenvolvimento, intervalos de 100 ticks e temperatura de avaliação 0,3.

| Partidas | Passageiros entregues | Média |
| --- | --- | ---: |
| Desenvolvimento antes do passo, seeds 850001 e 850002 | 93 e 67 | 80 |
| Treino, seeds 599499047943 e 330553737136 | 71 e 111 | 91 |
| Desenvolvimento após o passo, mesmas duas seeds | 84 e 34 | 59 |

O [registro do PPO](../../artifacts/agents/londres-fiel/attention-controls-smoke/update-0001.json) contém 296 decisões de treino e quatro épocas sobre esses dados. As três normas de gradiente do ator nas projeções de consulta, chave e valor foram 0,1641, 0,1354 e 0,08995. A norma da mudança dos pesos de atenção foi 0,20088. Durante a [avaliação após o passo](../../artifacts/agents/londres-fiel/attention-controls-smoke/dev-0001.json), 39 das 234 decisões pediram um recolhimento e houve 60 recusas no total. Este resultado serve para verificar o funcionamento e não justifica promover os pesos.

A [verificação de recarga](../../artifacts/agents/londres-fiel/attention-controls-smoke/serialization-check.json) comparou o carregador usado pela sessão pública e o ator restaurado diretamente a partir de `last.pt`. Os dois produziram os mesmos 36 planos, um comando por plano, e o mesmo histórico após os retornos do motor. O [teste de regressão](../../python/tests/test_london_controls.py) ainda confere a abertura sem locomotivas livres, a manutenção da rota ao alocar um trem, a transferência do vagão escolhido, a edição do trecho de fechamento e a soma das probabilidades no estado inicial.

A referência de execução aqui é o motor v6 do projeto. Os testes não reproduzem uma partida no aplicativo comercial nem validam outras seeds ou um limite máximo de pontuação.
