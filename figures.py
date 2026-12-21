"""Create figures and per-breed tables directly from saved run outputs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import ticker
import numpy as np
import pandas as pd

NAMES = ['pre_adam','pre_rlion','scratch_adam']
TITLES = ['ImageNet + Adam','ImageNet + Refined Lion','С нуля + Adam']
INK = '#13476a'
ORANGE = '#a54216'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.titleweight':'semibold','savefig.facecolor':'white'})


def short_name(name):
    return name.split('-',1)[-1].replace('_',' ')


def curves(history, column, axis_name, path):
    fig, axes = plt.subplots(1,3,figsize=(8.1,2.65), sharey=True, layout='constrained')
    for ax, (name,title) in zip(axes, zip(NAMES,TITLES)):
        frame = history[name]
        for key,label,color,marker,style in [('train','Обучение',INK,'o','-'),('val','Валидация',ORANGE,'s','--')]:
            values = frame[key+'_'+column]
            ax.plot(frame.epoch, values, style, marker=marker, color=color, markersize=4, linewidth=1.5, label=label)
        ax.set_title(title,fontsize=10.4)
        ax.set_xlabel('Эпоха')
        ax.set_xticks(frame.epoch)
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel(axis_name)
    if column != 'loss':
        axes[0].set_ylim(0, min(1., max(.1, np.ceil(10*max(frame[split+'_'+column].max() for frame in history.values() for split in ('train','val')))/10+.1)))
        axes[0].yaxis.set_major_formatter(ticker.PercentFormatter(1, decimals=0))
    axes[0].legend(frameon=False, fontsize=8.5, loc='upper left' if column != 'loss' else 'upper right', borderaxespad=.2, labelspacing=.3)
    fig.savefig(path, dpi=210)
    plt.close(fig)


def heatmap(cm, path):
    fig,ax = plt.subplots(figsize=(5.4,4.05),layout='constrained')
    shares = cm / cm.sum(axis=1,keepdims=True)
    image=ax.imshow(shares, cmap='Blues',interpolation='nearest',vmin=0,vmax=1,aspect='equal')
    marks=[0,19,39,59,79,99,119]
    ax.set(xticks=marks,yticks=marks,xticklabels=[i+1 for i in marks],yticklabels=[i+1 for i in marks],
           xlabel='Предсказанный класс',ylabel='Истинный класс')
    fig.colorbar(image, ax=ax, shrink=.9, format=ticker.PercentFormatter(1, decimals=0),
                 label='Доля снимков истинного класса')
    fig.savefig(path, dpi=230)
    plt.close(fig)


def render(results,cache):
    info=json.loads((results/'data.json').read_text())
    manifest=pd.read_csv(results/'manifest.csv')
    classes=manifest.sort_values('target').drop_duplicates('target').breed.to_list()
    histories={n:pd.read_csv(results/f'{n}_history.csv') for n in NAMES}
    chosen=max(NAMES,key=lambda n:histories[n].val_recall.max())
    folder=results/'figures'
    folder.mkdir(exist_ok=True)
    for key,label in [('loss','Перекрёстная энтропия'),('recall','Macro Recall'),('precision','Macro Precision'),('accuracy','Accuracy')]:
        curves(histories,key,label,folder/f'{key}.png')
    for name in NAMES:
        cm=np.loadtxt(results/f'{name}_confusion.csv',delimiter=',',dtype='int64')
        heatmap(cm, folder/f'{name}_confusion.png')
        tp=cm.diagonal()
        per_class=pd.DataFrame(dict(id=np.arange(len(cm)), breed=classes, support=cm.sum(1),correct=tp,
                                    precision=np.divide(tp,cm.sum(0),out=np.zeros(len(tp)),where=cm.sum(0)!=0),
                                    recall=tp/cm.sum(1)))
        per_class.to_csv(results/f'{name}_classes.csv',index=False)
    cm=np.loadtxt(results/f'{chosen}_confusion.csv',delimiter=',',dtype='int64')
    error_matrix=cm.copy()
    np.fill_diagonal(error_matrix,0)
    errors=[(int(a),int(b),int(error_matrix[a,b])) for a,b in np.ndindex(cm.shape) if error_matrix[a,b]>0]
    errors.sort(key=lambda row:(-row[2],row[0],row[1]))
    pd.DataFrame([(classes[a],classes[b],v,int(cm[a].sum())) for a,b,v in errors],
                 columns=['true_breed','predicted_breed','count','support']).to_csv(results/'error_pairs.csv',index=False)
    pred=pd.read_csv(results/f'{chosen}_predictions.csv').merge(manifest[['path','index']],on='path',validate='one_to_one')
    a,b,_=errors[0] if errors else (0, 1, 0)
    rng=np.random.default_rng(42)
    correct=pred[pred.target.eq(pred.predicted)]
    wrong=pred[~pred.target.eq(pred.predicted)]
    def pick(preferred,fallback,used):
        subset=preferred[~preferred.path.isin(used)]
        if subset.empty:
            subset=fallback[~fallback.path.isin(used)]
        if subset.empty:
            return None
        return subset.iloc[int(rng.integers(len(subset)))]
    preferred=[(correct[correct.target.eq(a)],correct), (correct[correct.target.eq(b)],correct),
               (wrong[wrong.target.eq(a)&wrong.predicted.eq(b)],wrong), (wrong[wrong.target.eq(b)&wrong.predicted.eq(a)],wrong)]
    rows=[]
    for subset,fallback in preferred:
        rows.append(pick(subset,fallback,[r.path for r in rows if r is not None]))
    images=np.memmap(cache/'images.u8',mode='r',dtype='uint8',shape=(len(manifest),info['size'],info['size'],3))
    fig,axes=plt.subplots(2,2,figsize=(5.55,4.85))
    fig.subplots_adjust(left=.02,right=.98,top=.99,bottom=.08,wspace=.02,hspace=.24)
    records=[]
    for i,(ax,row) in enumerate(zip(axes.flat,rows)):
        ax.set_axis_off()
        if row is None:
            ax.text(.5, .5, 'Нет второго примера' if i % 2 else 'Нет примеров',
                    ha='center', va='center', transform=ax.transAxes)
            continue
        ax.imshow(images[int(row['index'])],interpolation='nearest')
        ax.text(.5,-.043,'АБВГ'[i],color='black',ha='center',va='top',transform=ax.transAxes,
                family='DejaVu Serif',fontsize=12)
        true=short_name(classes[int(row.target)])
        prediction=short_name(classes[int(row.predicted)])
        records.append(dict(id='АБВГ'[i],path=row.path,true=true,predicted=prediction,confidence=float(row.confidence)))
    fig.savefig(folder/'examples.png',dpi=190,bbox_inches='tight',pad_inches=.02)
    plt.close(fig)
    pd.DataFrame(records).to_csv(results/'examples.csv',index=False)
    if (results/'selected.json').is_file():
        if json.loads((results/'selected.json').read_text())['run'] != chosen:
            raise ValueError('Validation history does not match the selected model')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=Path('results'))
    parser.add_argument('--cache',type=Path,default=Path('cache'))
    args=parser.parse_args()
    render(args.results,args.cache)
