# Embarques em trilhos retirados no simulador de Mini Metro

Artigo em português sobre o generalista de 76 pesos de Londres e a partida da semente 42. O manuscrito usa a classe oficial de conferência IEEEtran, com bibliografia numérica e papel carta. A identificação coletiva descreve o projeto. Nenhum nome pessoal, afiliação acadêmica ou publicação em congresso foi presumida.

O Apêndice B contém o guia **Onde conferir cada achado**, que associa as perguntas da investigação às figuras, às tabelas e aos registros correspondentes. A Figura 8 acompanha a fila e o anel da estação 27 nos últimos 30 segundos da partida histórica.

## Ler, compilar e editar

Abra **main.tex** como documento principal. **referencias.bib** contém a bibliografia. As figuras vetoriais e as capturas já estão prontas. Em um sistema com TeX Live, IEEEtran, BibTeX, as fontes tradicionais do LaTeX e suporte ao português, execute o comando a seguir a partir desta pasta.

~~~sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
~~~

Outra opção é importar o ZIP completo em um editor de LaTeX e escolher pdfLaTeX e o documento principal acima. A leitura e a compilação dispensam o simulador e o ambiente de treinamento. O pacote inclui todos os arquivos de conteúdo. A distribuição de TeX fornece a classe e os pacotes.

## O que está incluído

| Material | Caminho dentro do projeto |
|---|---|
| Texto principal, tabelas e referências | main.tex e referencias.bib |
| Apêndices imprimíveis de pesos, fontes e imagens | coeficientes.tex, reproducao.tex e galeria.tex |
| Todos os quadros PNG do atlas, sem redução das imagens originais no pacote | capturas/ |
| Sete figuras em PDF vetorial | figuras/ |
| Mapeamento das 32 capturas com descrição, dimensões e SHA-256 | dados/capturas.json |
| Replays completos de Londres 42, com observações e propostas | dados/replay-v4.jsonl.gz e dados/replay-v5.jsonl.gz |
| Eventos individuais por tick nos dois motores | dados/eventos-v4.jsonl.gz e dados/eventos-v5.jsonl.gz |
| Checkpoint exportado em 76 coeficientes e sua identificação | dados/pesos.json |
| Síntese das 36 avaliações e relatos por partida | dados/intervencoes.json, dados/36-partidas.jsonl e dados/partidas/ |
| Resultado do bloqueio parcial de embarque e regra de controle | dados/stats-control.json e dados/controle-parcial.patch |
| Nota técnica do commit corretivo e comparativo com a referência comercial | dados/nota-da-correcao.md e dados/auditoria-da-correcao.json |
| Auditoria do tempo de atendimento ao posicionar uma locomotiva na extremidade | dados/posicionamento-v4.md |
| Auditoria independente v5, manifesto e segundo replay da semente 43 | dados/verificar-v5-original.py, dados/manifesto-v5.json e dados/seed43.* |
| Linhagem, calibração do posicionamento e painéis de avaliação já existentes | dados/dispatch-*.json, conditions.json, ranking.json, painel-*.jsonl e london-seed42-windows-v3.json dentro de dados/ |
| Cálculo das notas, filtros, memória e busca de pesos no projeto original | implementacao/ |
| Inventário de integridade de todo o pacote | SHA256SUMS |

O suplemento reúne material próprio do simulador e dos experimentos. Nenhum executável ou recurso gráfico proprietário do jogo comercial é necessário ou incluído. Os números preservam a distinção entre o ator de 76 coeficientes e o especialista temporal da Figura 2. O total de 36 inclui controles que compartilham a mesma semente e um único conjunto de pesos.

## Conferir os números, sem executar o jogo

Python 3.10 ou posterior, somente com a biblioteca padrão, é suficiente para recontar os resultados, reconstruir a decisão dos cinco trens e verificar os experimentos. O verificador compara o recálculo com o resumo arquivado sem alterar os dados. As contagens são comparadas exatamente. Para resultados em ponto flutuante, admite-se uma tolerância absoluta ou relativa de 10⁻¹² por causa de diferenças de arredondamento entre versões de Python. Para obter o resumo recalculado em JSON, execute também `python3 scripts/analise.py`.

~~~sh
shasum -a 256 -c SHA256SUMS
python3 scripts/verificar.py
~~~

As verificações cobrem o hash de cada replay descomprimido, o placar em cada observação, a sequência de decisões truncada no primeiro veto, o pareamento dos controles por tipo de comando e proximidade no tempo, os 18 registros de embarque sob v5 as notas da escolha no tick 19.100 e a fila da estação 27 nos últimos 30 segundos da v4. Para as partidas livres das sementes 42 e 43, o verificador físico independente reconstrói o nascimento de cada ligação a partir das edições. Os escores internos da decisão são reconstruções numéricas, não valores adicionais gravados pelo ator no episódio.

Para recriar as sete figuras vetoriais, as tabelas de pesos e o catálogo de imagens em um ambiente Python separado, execute os comandos abaixo. As versões observadas nesta compilação estão em requirements-figuras.txt. Não há treino nem nova partida nesse fluxo.

~~~sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-figuras.txt
python scripts/graficos.py
python scripts/apendices.py
latexmk -pdf main.tex
~~~

Os arquivos experimento.py, analisar.py, rodar.sh e observador-v5.rs em dados/ são cópias históricas do procedimento de geração. Seus caminhos originais referem-se ao checkout completo e à extensão nativa daquela experiência. Não são necessários para executar a auditoria offline deste pacote. O binário do simulador e os vídeos ficam fora do ZIP do projeto LaTeX.

## Proveniência das capturas

Os quadros são replays renderizados com a geometria e os estados arquivados do simulador, com relógio, placar e legenda do reprodutor. O texto e o catálogo distinguem a primeira renderização em cor saturada, a revisão de paleta da mesma partida v4 e a partida executada sob v5. A versão intermediária de 881 pontos aparece somente no atlas como G32 e não foi usada nas análises da v5 final. Há 32 arquivos em resolução original. Duas duplas são cópias byte a byte, conforme os hashes. As quatro extrações do vídeo revisado em velocidade normal correspondem aos índices de quadro 2013, 9550, 14400 e 23564 a 30 fps e 60 ticks simulados por segundo. G17 foi retirado no instante 150 s do vídeo inicial a 8×.

No checkout do projeto, os vídeos que permitem localizar os mesmos quadros ficam nos caminhos abaixo.

| Vídeo | Caminho a partir da raiz do repositório |
|---|---|
| Partida histórica, primeira paleta, 8× | artifacts/videos/londres-seed42-2465-8x.mp4 |
| Mesma partida histórica, paleta revisada, 8× | artifacts/videos/londres-seed42-2465-revisada-8x.mp4 |
| Mesma partida histórica, paleta revisada, velocidade normal | artifacts/videos/londres-seed42-2465-revisada-completa.mp4 |
| Partida corrigida, 908 entregas, 8× | artifacts/videos/londres-seed42-regras-v5-908-8x.mp4 |

A dinâmica v4 corresponde a a87b924 e a correção v5 a 56f5fa0. O componente de despacho com posicionamento era experimental e estava no espaço de trabalho. As fontes preservadas e os hashes do ator identificam o controlador efetivamente usado. O registro estático de referência refere-se ao Mini Metro+ para macOS, versão 1.10.0, build 94. Os quadros de jogo e os resultados quantitativos foram obtidos no simulador.
