from pathlib import Path
import json,hashlib
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];C=ROOT/'capturas'
w=json.loads((ROOT/'dados/pesos.json').read_text())['weights']
groups=[
('Viagem e origem',[
'Constante da viagem','Passageiros compatíveis','Tamanho da fila','Pressão da origem','Pressão × compatíveis','Demanda ainda sem serviço','Demanda sem serviço × pressão','Duração geométrica aproximada','Compatíveis por duração ajustada','Demanda de retorno','Indicador de redesenho','Serviço da rota abandonada','Tamanho da rota anterior no redesenho','Origem sem linha em serviço','Distância ajustada ao trem mais próximo','Linha anteriormente vazia','Fila relativa à capacidade da estação','Origem circular × compatíveis','Ordem recente na linha','Compatíveis limitados a seis']),
('Veículo, melhorias e equipamento',['Locomotiva de estoque','Passageiros a bordo','Trem já pertence à linha','Mesmo traçado e perto da coleta','Trem movido recentemente','Serviço por veículo da linha doadora','Compatíveis limitados à capacidade nominal','Prioridade de nova linha','Prioridade de vagão','Prioridade de túneis','Vagão na linha em serviço','Integração × pressão','Integração × fila']),
('Congestionamento',['Urgência × compatíveis limitados','Urgência × alivia excesso','Recência de ordem na estação','Recência × urgência','Redesenho × passageiros na linha','Compatíveis limitados ao excesso','Constante da integração','Urgência da integração','Estoque de integrações × pressão','Pressão de pelo menos 0,95','Sem serviço × urgência','Urgência × excesso de fila','Pressão da linha doadora','Redesenho × ocupantes do trem','Trem vazio × urgência']),
('Momento de agir',['Constante do disparo','Maior pressão','Maior pressão ao quadrado','Segunda maior pressão','Diferença de pressões se mudou o alvo','Número de estações com pressão alta','Maior fila visível','Número de trens','Última tentativa recusada','Há locomotiva de estoque']),
('Equipamento suplementar e posição',['Constante da integração adicional','Pressão na estação','Urgência da estação','Fila na estação','Estação sem serviço × pressão','Estoque de integrações','Estação circular','Urgência × fila acima de seis','Constante do vagão adicional','Maior fila na linha','Maior pressão na linha','Passageiros na frota da linha','Vagões já alocados','Plano coloca trem de estoque','Vagões de estoque','Integração isolada após recusa','Posição do trem de estoque','Posição do trem remanejado'])]
out=[];i=0
for name,names in groups:
    out.extend([r'\par\medskip\noindent\begin{minipage}{\columnwidth}',r'\small\textbf{'+name+r'}\par\smallskip',r'\footnotesize\setlength{\tabcolsep}{3pt}\begin{tabularx}{\columnwidth}{@{}rrY@{}}\toprule',r'$i$ & $w_i$ & Sinal ou controle\\\midrule'])
    for label in names:
        val=f'{w[i]:+.3f}'.replace('.','{,}');out.append(f'{i} & \u0024{val}\u0024 & '+label.replace('×',r'$\times$')+r'\\');i+=1
    out.append(r'\bottomrule\end{tabularx}\end{minipage}\par')
assert i==76
(ROOT/'coeficientes.tex').write_text('\n'.join(out)+'\n')
g=[
('Primeira renderização da partida histórica',
 'A mesma cor saturada identifica trens com estados de serviço diferentes. Os dois últimos quadros foram decodificados de vídeos com velocidades distintas e mostram o mesmo estado terminal.',
 [('video-inicial-frame-0','Início · 0 entregas'),('video-inicial-frame-2400','0 min 40 s · 6 entregas'),('video-inicial-frame-36000','10 min · 615 entregas'),('video-inicial-qc-middle-8','10 min · conferência do vídeo a 8×'),('video-inicial-frame-75600','21 min · 2.452 entregas'),('video-inicial-frame-75900','Derrota · 2.465 entregas'),('video-inicial-decoded-end-1','Fim do vídeo em tempo normal'),('video-inicial-decoded-end-8','Fim do vídeo acelerado a 8×')]),
('Partida histórica com paleta revisada',
 'Os trilhos anteriores ocupados aparecem em tons claros. As regras e os passageiros permanecem os da v4. A cópia publicada de 20 minutos é idêntica ao quadro nativo no mesmo instante.',
 [('v4-revisada-frame-0','Início · 0 entregas'),('v4-revisada-frame-2400','0 min 40 s · 6 entregas'),('v4-revisada-frame-36000','10 min · 615 entregas'),('v4-revisada-frame-60000','16 min 40 s · 1.561 entregas'),('v4-revisada-frame-72000','20 min · 2.213 entregas'),('v4-publicada-20min','20 min · cópia publicada'),('v4-revisada-frame-75600','21 min · 2.452 entregas'),('v4-revisada-frame-75900','21 min 05 s · 2.465 entregas')]),
('Detalhes do vídeo e de quatro instantes de decisão',
 'Os quadros extraídos do vídeo preservam o relógio e a pontuação da partida. No instante do primeiro evento irregular, o vídeo em tempo normal amostra um estado a cada dois ticks. O evento ocorreu no tick 4.025 e o quadro abaixo é o imediatamente posterior.',
 [('v4-inicial-20min','20 min · imagem da primeira paleta'),('v4-revisada-corrected-20m','20 min · revisão visual da paleta'),('v4-video-t4026','Tick 4.026 · 17 entregas'),('v4-video-t19100','Tick 19.100 · 196 entregas'),('v4-video-t28800','8 min · 406 entregas'),('v4-video-t47128','Fim comum · 999 entregas na v4'),('v4-revisada-decoded-end-1','Fim revisado em tempo normal'),('v4-revisada-decoded-end-8','Fim revisado no vídeo a 8×')]),
('Partida corrigida e registro de versão intermediária',
 'Os sete primeiros quadros representam a v5 final com 908 entregas. G27 e G28 são cópias idênticas do quadro publicado. G32 é a captura de uma compilação intermediária com 881 entregas, preservada por completude documental e excluída de todos os resultados.',
 [('v5-frame-0','Início da v5 final'),('v5-frame-19200','5 min 20 s · 189 entregas'),('v5-8min-public-g','8 min · 399 entregas'),('v5-publicada-8min','8 min · cópia publicada'),('v5-frame-38400','10 min 40 s · 643 entregas'),('v5-frame-47128','13 min 05 s · 908 entregas'),('v5-final-decoded','Fim do vídeo final · 908 entregas'),('v5-frame-46629','Versão intermediária · 881 entregas')])]
tex=[]; rows=[];i=0
for k,(title,lead,items) in enumerate(g):
    if k==0: tex.append(r'\section{Atlas de capturas da partida}\label{ap:atlas}')
    else:tex.append(r'\clearpage')
    tex.extend([r'\subsection*{'+title+'}',r'\noindent '+lead+r'\par\medskip\centering'])
    for j,(fname,label) in enumerate(items):
        i+=1;p=C/(fname+'.png');im=Image.open(p);im.verify()
        desc=f'G{i:02d}';rows.append({'id':desc,'arquivo':p.name,'serie':title,'descricao':label,'pixels':list(im.size),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
        tex.append(r'\begin{minipage}[t]{.486\textwidth}\centering\includegraphics[width=\linewidth,height=.173\textheight,keepaspectratio]{'+p.name+r'}\par\smallskip{\footnotesize\textbf{'+desc+r'}\enspace '+label.replace('×',r'$\times$')+r'}\end{minipage}'+(r'\hfill' if j%2==0 else r'\par\medskip'))
assert i==32 and set(r['arquivo'] for r in rows)=={f.name for f in C.glob('*.png')}
(ROOT/'galeria.tex').write_text('\n'.join(tex)+'\n')
(ROOT/'dados/capturas.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
