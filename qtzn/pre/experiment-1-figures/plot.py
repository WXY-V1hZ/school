"""Run with code/.venv/bin/python experiment-1-figures/plot.py."""
from pathlib import Path
import os

OUT = Path(__file__).resolve().parent
DATA = OUT.parent / "code/experiment1-results"
os.environ.setdefault("MPLCONFIGDIR", str(DATA / ".mpl"))
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

mpl.rcParams.update({"font.family":"Noto Sans CJK JP", "font.size":12,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#bac5cf","text.color":"#142d42",
                     "axes.labelcolor":"#324d63","axes.unicode_minus":False})
from matplotlib import font_manager
font_manager.fontManager.addfont(str(Path.home()/'.local/share/fonts/windows/simhei.ttf')) if (Path.home()/'.local/share/fonts/windows/simhei.ttf').exists() else None
if 'SimHei' in font_manager.get_font_names():
    mpl.rcParams["font.family"]='SimHei'
def save(fig,name):
    fig.tight_layout(pad=1.1)
    fig.savefig(OUT/(name+'.png'),dpi=170,bbox_inches="tight")
    plt.close(fig)

p = pd.read_csv(DATA/'test/pairs.csv')
h = pd.read_csv(DATA/'test/history.csv')
d = pd.read_csv(DATA/'test/decisions.csv')
grid = pd.read_csv(DATA/'grid.csv').groupby(['pm','pc']).gap.mean().unstack()
fig,ax=plt.subplots(figsize=(10.6,6))
im=ax.imshow(grid,origin='lower',cmap='YlGnBu_r',vmax=50,aspect='auto')
for i,j in np.ndindex(grid.shape):
    v=grid.iloc[i,j]
    ax.text(j,i,f'{v:.1f}',ha='center',va='center',color='white' if v<32 else '#193a55',fontsize=10)
ax.add_patch(plt.Rectangle((1.52,5.52),.96,.96,fill=False,color='#ff8833',lw=2.5))
ax.set(xticks=range(11),xticklabels=grid.columns,yticks=range(11),yticklabels=grid.index,
       xlabel='交叉概率 pc',ylabel='变异概率 pm')
fig.colorbar(im,ax=ax,extend='max',label='平均 Gap（%）')
save(fig,'grid')

colors=['#143e67','#10a08b','#ce4829','#9163b5']
labels=['A 固定','B 人工','C 模型有反馈','D 模型无反馈']
def lines(ax,table):
    for arm,c,l,m in zip('ABCD',colors, labels,['o','x','s','^']):
        ax.plot(table.index,table[arm],color=c,label=l,marker=m,ms=6,lw=2,ls='--' if arm=='B' else '-')
    ax.grid(axis='y',alpha=.22)
    ax.set_xticks(table.index)
fig,ax=plt.subplots(figsize=(10,4.2))
lines(ax,h[h.gen>0].groupby(['gen','arm']).gap.mean().unstack())
ax.set(xlabel='已完成代数',ylabel='平均 Gap（%）')
ax.legend(ncol=2,frameon=False)
save(fig,'convergence')

fig,axes=plt.subplots(1,2,figsize=(12,4.4),sharey=True)
for ax,k,label,start in zip(axes,['next_pc','next_pm'],['交叉概率 pc','变异概率 pm'],[.2,.6]):
    table=d.groupby(['gen','arm'])[k].mean().unstack()
    table['A']=start
    table.loc[0]=start
    lines(ax,table.sort_index())
    ax.set(ylim=(0,1),title=label,xlabel='决策时点（代）')
fig.legend(*axes[0].get_legend_handles_labels(),ncol=4,loc='upper center',frameon=False,bbox_to_anchor=(.5,1.09))
save(fig,'params')

fig,axes=plt.subplots(1,2,figsize=(11.5,4.5),sharey=True)
for ax,k,title in zip(axes,['C-A','C-D'],['C 对固定基线 A','C 对无反馈模型 D']):
    ax.axvline(0,color='#50667b',lw=1,ls='--')
    for y,(name,g) in enumerate(p.groupby('name')):
        xs=g[k].sort_values()
        ax.scatter(xs,y+np.linspace(-.17,.17,len(xs)),s=27,c=np.where(xs<0,'#139885','#ce4829'),alpha=.66)
        ax.scatter(xs.mean(),y,s=67,marker='D',color='#152e4a',edgecolor='white')
    ax.set(yticks=range(6),yticklabels=sorted(p.name.unique()),xlabel='配对 Gap 差（百分点）',title=title)
    ax.grid(axis='y',alpha=.18)
axes[0].invert_yaxis()
save(fig,'paired')
