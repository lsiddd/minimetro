# Treino do especialista depois de 1.000 entregas em Londres v6

Em 9 de dezembro de 2026, o experimento `.26` começou com o modelo `models/london-attention-swa160-mask65-v6.pt`. O jogo começa no tick zero. Até a primeira decisão com pelo menos 1.000 entregas, o agente usa uma cópia congelada dessa rede. Daí em diante, a segunda cópia continua aprendendo por PPO. Ambas recebem somente observações públicas e decidem a cada 65 ticks, inclusive quando o motor interrompe o avanço para oferecer uma recompensa semanal.

Por atualização, o treino coleta duas continuações por cidade em seis cidades novas ou reutilizadas. Cada cidade participa de duas atualizações consecutivas, sempre com novas ações amostradas da política corrente. O estado restaurado inclui o simulador e o histórico público obtidos jogando a abertura. O orçamento é de 120 atualizações. O primeiro teste reproduziu exatamente os resultados do modelo de origem nas 16 partidas de desenvolvimento, inclusive os ticks e as contagens de ações e recusas.

| Medida | Antes de treinar o especialista | Após a primeira atualização |
| --- | ---: | ---: |
| Média de entregas nas 16 cidades de desenvolvimento | 1.337,81 | 1.328,44 |
| Partidas melhores / piores / iguais ao modelo de origem | — | 7 / 9 / 0 |

A primeira atualização usou 1.632 decisões tardias de 12 partidas completas em seis cidades sem interseção com as 4.249 seeds de treino anteriores presentes nos registros consultados. Os 63 tensores do especialista mudaram. Os 63 tensores da abertura ficaram idênticos, inclusive bit a bit. As normas do gradiente de política nas projeções Q, K e V foram 0,335, 0,376 e 0,327 na medição do treinador.

No treino, as diferenças absolutas de placar entre os dois finais a partir da mesma abertura foram 131, 16, 20, 119, 101 e 56 entregas. Esses jogos ilustram a variação que sobra depois da abertura. A média de desenvolvimento caiu 9,38 entregas e não justifica promover esse primeiro checkpoint. Nenhum painel oficial foi usado neste teste.

Os resultados por seed, o arquivo de verificação e as cópias locais dos pesos ficam em `artifacts/agents/londres-fiel/late65-design/`. O protocolo e os registros de cada atualização ficam em `artifacts/agents/londres-fiel/attention-ppo-26-late65/`.
