"""Produce vector PDF graphics from the archived data, with no game execution."""
import bisect, collections, math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from analise import ROOT, main, read, rows, replay

F=ROOT/'figuras';F.mkdir(exist_ok=True)
w4='#14516a';w5='#a94c2c';pale='#dddddd';ink='#20252b'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':9,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#6c7378','xtick.color':ink,'ytick.color':ink,'axes.labelcolor':ink,'text.color':ink,'pdf.fonttype':42,'axes.axisbelow':True,'figure.constrained_layout.use':True,'savefig.transparent':False})
an,ages,evs=main()
fmt=lambda n,pos=None:format(n,',.0f').replace(',','.')
def light(ax):
    ax.grid(axis='y',color='#e4e6e8',lw=.65);ax.tick_params(length=2.5,width=.55)
def finish(fig,name):fig.savefig(F/(name+'.pdf'),metadata={'Creator':'Análise dos replays de Londres'});plt.close(fig)
def series(ax,events,key,color,ls,label,end):
    times=[r[0] for r in events if r[1]==key];xs=[0]+times+[end]
    ax.step([t/3600 for t in xs],[0]+list(range(1,len(times)+1))+[len(times)],where='post',color=color,lw=1.65,linestyle=ls,label=label)
    ax.scatter([end/3600],[len(times)],s=18,facecolor='white',edgecolor=color,zorder=5)
fig,ax=plt.subplots(1,2,figsize=(7.05,2.58))
for a,k,title in zip(ax,['delivered','transfer'],['(a)  Passageiros entregues','(b)  Eventos de transferência']):
    for v,end,col,ls in [(4,75900,w4,'-'),(5,47128,w5,'--')]:
        series(a,evs[v],k,col,ls,'v4 histórica' if v==4 else 'v5 corrigida',end)
    a.axvline(47128/3600,color='#707982',lw=.85,linestyle=':');a.set(xlabel='Tempo simulado (min)',ylabel='Total acumulado',xlim=(0,22),ylim=(0,2600 if k=='delivered' else 1160));a.set_xticks([0,5,10,15,20]);a.yaxis.set_major_formatter(FuncFormatter(fmt));a.set_title(title,loc='left');light(a)
ax[0].legend(frameon=False,loc='upper left',fontsize=7);ax[0].annotate('Fim da v5',(47128/3600,0),(47128/3600+.35,220),fontsize=7,color='#555b61')
finish(fig,'trajetorias')
fig,a=plt.subplots(figsize=(3.38,2.2))
for v,col,ls in [(4,w4,'-'),(5,w5,'--')]:
    x=sorted(z/60 for z in ages[v]);a.step(x,[(i+1)/len(x)*100 for i in range(len(x))],where='post',color=col,linestyle=ls,lw=1.7,label=f'v{v}')
a.axhline(50,color='#8b8b8b',lw=.8,ls=':');a.set_xscale('log');a.set_xticks([1/3,1,3,10,30,100],['0,33','1','3','10','30','100']);a.set(xlabel='Tempo entre edições da mesma cor (s, escala log)',ylabel='Intervalos acumulados (%)',ylim=(0,101));a.legend(frameon=False,loc='lower right');light(a);finish(fig,'duracao')
fig,axs=plt.subplots(1,2,figsize=(7.05,2.58),sharey=True)
mat=read('intervencoes.json')['bloquear_todas_as_propostas_com_troca_total']
for ax,v,col in zip(axs,(4,5),(w4,w5)):
    for i,s in enumerate(range(42,48)):
        r=mat[str(s)][str(v)]
        ax.plot([s,s],[r['todas'],r['livre']],color='#a2adb4',lw=1.2,zorder=1)
        ax.scatter(s,r['livre'],color=col,s=29,marker='o',label='Livre' if i==0 else None);ax.scatter(s,r['todas'],edgecolor=col,facecolor='white',s=26,marker='s',label='Veto' if i==0 else None)
    ax.set_title(('(a)  v4 histórica' if v==4 else '(b)  v5 corrigida'),loc='left');ax.set_xticks(range(42,48));ax.set(xlabel='Seed de Londres',ylim=(0,2700),xlim=(41.5,47.5));ax.yaxis.set_major_formatter(FuncFormatter(fmt));light(ax)
axs[0].set_ylabel('Entregas até a derrota');axs[1].legend(loc='upper left',frameon=False,ncols=2);finish(fig,'veto')
fig,a=plt.subplots(figsize=(3.4,2.14))
fleet=an['decisao']['fleet'];ids=[130,131,127,129,124];scores=[fleet[i]['score'] for i in ids]
a.barh(range(5),scores,color=[w4,'#7097a8','#aab7bd','#aab7bd','#aab7bd'],height=.56)
for i,x in enumerate(scores):a.text(x+.06,i,f'{x:.2f}'.replace('.',','),va='center',fontsize=7.7)
a.set_yticks(range(5),[f'Trem {i}' for i in ids]);a.invert_yaxis();a.set(xlabel='Nota interna da mesma rota',xlim=(0,4.6));a.spines['left'].set_visible(False);a.tick_params(axis='y',length=0);finish(fig,'notas')
fig,a=plt.subplots(figsize=(3.4,2.14));sp=read('london-seed42-windows-v3.json');pts=[(0,sp['initial_general_model']['score'])]+[(v['candidate_budget'],v['best_score']) for v in sp['progress']]
a.step(*zip(*pts),where='post',lw=1.8,c=w4);a.scatter(*pts[-1],c=w4,s=20);a.set(xlabel='Candidatos avaliados no especialista',ylabel='Melhor placar observado',xlim=(0,395),ylim=(1480,1835));a.set_xticks([0,96,192,288,384]);a.yaxis.set_major_formatter(FuncFormatter(fmt));light(a);finish(fig,'especialista')
fig,axs=plt.subplots(1,2,figsize=(7.05,1.95))
for i,ax in enumerate(axs):
    ax.set(xlim=(-.25,3.1),ylim=(-.55,1.2));ax.axis('off')
    if i==0:
        nodes={7:(.15,.1),2:(1.45,.55),3:(2.8,.55)};active=(3,2);ret=(7,2);board=7
        tt='(a)  Tick 4.025 · uma extremidade comum'
    else:
        nodes={35:(.17,.02),27:(1.45,.02),7:(1.52,.82),1:(2.78,.82)};active=(7,1);ret=(35,27);board=35
        tt='(b)  Tick 7.180 · nenhuma estação comum'
    for pair,color,ls in [(ret,'#ae705e','--'),(active,'#b52827','-')]:
        p,q=(nodes[k] for k in pair);ax.plot([p[0],q[0]],[p[1],q[1]],ls=ls,color=color,lw=2.4,zorder=1)
    for k,(x,y) in nodes.items():
        ax.scatter(x,y,s=73,edgecolor=ink,facecolor='white',lw=1.1,zorder=3);ax.text(x,y+.17,str(k),ha='center',va='bottom',fontsize=8)
    x,y=nodes[board];ax.annotate('embarque',xy=(x,y-.055),xytext=(x+.32,-.44),ha='center',fontsize=7.5,arrowprops={'arrowstyle':'->','color':ink,'lw':.8});ax.set_title(tt,loc='left',fontsize=8.2)
finish(fig,'arestas')

# Observations before each decision, sampled every 20 ticks. Do not interpolate
# the terminal state: its summary contains no station observation.
last = []
for decision in replay(4)[0]:
    t = decision['tick']
    if t >= 74100:
        station = next(s for s in decision['observation']['stations'] if s['id'] == 27)
        last.append(((t - 74100) / 60, len(station['queue']), 100 * station['pressure']))
seconds, queue, pressure = zip(*last)
fig, axes = plt.subplots(2, 1, figsize=(3.48, 2.22), sharex=True)
for ax, values, ylabel, yrange, ticks in zip(
    axes, [queue, pressure], ['Pessoas na fila', 'Anel (%)'], [(6, 12), (37, 104)],
    [[7, 9, 11], [40, 70, 100]]
):
    ax.step(seconds, values, where='post', color=w4, lw=1.6)
    ax.axvline(1/3, color='#676d72', lw=1.0, ls=':')
    ax.set(xlim=(-.5, 30.5), ylim=yrange, ylabel=ylabel, yticks=ticks)
    light(ax)
axes[1].set_xticks([0, 10, 20, 30], ['20:35', '20:45', '20:55', '21:05'])
axes[1].set_xlabel('Tempo de jogo (min:s)')
finish(fig, 'estacao-final')
