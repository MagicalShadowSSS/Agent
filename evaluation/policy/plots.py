import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from PIL import Image
def plots(summary,dest,complete):
    D,R,L,F,Q='Direct Ranking','Random Selection','LLM Selection','Fixed Questions + Value Selection','QGEA'
    names=['zh_en','ja_en','fr_en','FBDB15K','FBYG15K','Overall']
    data={(r['dataset'],r['policy']):r for r in summary}
    ink='#19334a';teal='#007969';blue='#4675ab';grey='#91a6b8';red='#c7522c'
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#c9d3da','xtick.major.size':0,'ytick.major.size':0,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'pdf.fonttype':42})
    for tag,arms,labels in [('551_selection',[R,L,Q],['Random','LLM','QGEA / EVSI']),('552_evidence',[D,F,Q],['Direct','Fixed + EVSI','QGEA'])]:
        if not set(arms)<=complete:continue
        evidence=tag.startswith('552')
        fig,ax=plt.subplots(1,2,figsize=(9,3.65))
        fig.subplots_adjust(left=.075,right=.98,top=.78,bottom=.22,wspace=.24)
        for j,(a,metric,title) in enumerate(zip(ax,['hits1','mrr'],['Hits@1','MRR'])):
            sub=[data['Overall',policy] for policy in arms]
            y=np.array([100*float(r[metric]) for r in sub])
            prior=100*float(sub[0]['initial_'+metric])
            bottom=(np.floor(min(*y,prior)*2)/2)-.5
            a.set_ylim(bottom,max(*y,prior)+.55)
            a.grid(axis='y',lw=.65,color='#e3e9ef')
            a.set_axisbelow(True)
            a.set_title(('A    ' if not j else 'B    ')+title+' (%)',loc='left',weight='bold',fontsize=11,pad=10)
            xx=np.arange(3)
            a.set_xticks(xx,labels)
            a.tick_params(pad=6)
            a.set_xlim(-.56,2.56)
            if evidence:
                a.bar(xx,np.minimum(y,prior)-bottom,bottom=bottom,width=.61,color='#8aa4bf')
                a.bar(xx,y-prior,bottom=prior,width=.61,color=[teal if v>=prior else red for v in y])
                a.axhline(prior,color=ink,ls=(0,(3,3)),lw=.95)
                for x,v in zip(xx,y):
                    if v<prior:a.plot([x-.305,x+.305],[v,v],c=ink,lw=1.1)
                    a.annotate(f'{v:.3f}',(x,max(v,prior)),xytext=(0,5),textcoords='offset points',ha='center',weight='bold',fontsize=10)
                    if x:a.annotate(f'{v-prior:+.3f} pp',(x,bottom+.15),ha='center',fontsize=8.8,weight='bold',color='#102f46')
            else:
                a.bar(xx,y-bottom,bottom=bottom,width=.61,color=[grey,blue,teal])
                for x,v in zip(xx,y):a.annotate(f'{v:.3f}',(x,v),xytext=(0,5),textcoords='offset points',ha='center',weight='bold',fontsize=10)
            a.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(.5 if max(*y,prior)-bottom<3 else 1))
        fig.text(.075,.935,'Evidence gain relative to the initial ranking' if evidence else 'Question selection over a shared dynamic pool',fontsize=13,weight='bold')
        fig.text(.075,.037,'Run7 validation (n = 1,496)   /   Zoomed axes.   '+('Dashed line = initial score.   Green = gain.   Orange = loss.' if evidence else 'Random bars average ten seeds.   Each policy uses at most one query.'),fontsize=8.7)
        for ext in ['png','pdf']:
            with (dest/(tag+'.'+ext)).open('xb') as f:fig.savefig(f,format=ext,dpi=320)
        plt.close(fig)
        with Image.open(dest/(tag+'.png')) as im:
            im.thumbnail((1080,480))
            im.save(dest/(tag+'_preview.png'))
