#!/usr/bin/env python3
"""Compare retained untreated and tc-treated static controls (not paired replicates)."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze_static_locality import NODES, SITES, RATIOS, save

def ingress(root):
    with (root/'plots/request-analysis/per-ingress.csv').open() as f:
        return {(r['node'],int(r['phase']),r['ingress']):r for r in csv.DictReader(f)}

def summary(root):
    return json.loads((root/'plots/source-summary.json').read_text())

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);a=p.parse_args()
    sources=[(a.reference,'Untreated reference','--'),(a.campaign,'tc: +20 ms each direction','-')]
    fig,axes=plt.subplots(4,3,figsize=(16,17),layout='constrained')
    plt.rcParams.update({'svg.fonttype':'none'})
    for root,label,style in sources:
        rows=ingress(root);data=summary(root)
        for c,node in enumerate(NODES):
            for site,color,marker in zip(SITES,('#0072B2','#D55E00'),('o','s')):
                axes[0,c].plot(range(5),[float(rows[node,i,site]['ttft_median_ms']) for i in range(5)],color=color,marker=marker,linestyle=style,label=f'{label}; ingress {site}')
            for r,key in enumerate(('rtt_p90_ms','all_attempt_joint_attainment_pct','failed_requests'),1):
                axes[r,c].plot(range(5),[s[key] for s in data[node]],color='#777777' if style=='--' else '#009E73',marker='o' if style=='--' else 's',linestyle=style,label=label)
    for c,node in enumerate(NODES):
        for r,(title,unit) in enumerate((('Per-ingress client TTFT median','ms'),('Aggregate response p90 (valid responses)','ms'),('Joint SLO attainment (all attempts)','%'),('Failed measured attempts','requests'))):
            ax=axes[r,c];ax.set(title=f'{node}\n{title}',ylabel=unit,xlabel='UE allocation gNB2:gNB3',xticks=range(5),xticklabels=RATIOS);ax.grid(alpha=.2)
            ax.legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.26))
    fig.suptitle('Network-treatment comparison | same eight-UE distributions, 120 seconds per phase\nDashed: earlier untreated run; solid: selective cross-node delay; separate runs, not randomized paired trials')
    save(fig,a.campaign/'plots','untreated-versus-tc20')
    fig,axes=plt.subplots(1,2,figsize=(12,5.5),layout='constrained')
    for root,label,style in sources:
        rows=ingress(root)
        for ax,node in zip(axes,('gnb-2','gnb-3')):
            remote=next(x for x in SITES if x!=node)
            ax.plot(range(5),[float(rows[node,i,remote]['ttft_median_ms'])-float(rows[node,i,node]['ttft_median_ms']) for i in range(5)],linestyle=style,marker='o' if style=='--' else 's',color='#777777' if style=='--' else '#009E73',label=label)
    for ax,node in zip(axes,('gnb-2','gnb-3')):
        ax.axhline(0,color='#777777',linewidth=.7);ax.set(title=f'Backend {node}',ylabel='Remote minus local median client TTFT (ms)',xlabel='UE allocation gNB2:gNB3',xticks=range(5),xticklabels=RATIOS);ax.grid(alpha=.2);ax.legend(loc='upper center',bbox_to_anchor=(.5,-.22))
    fig.suptitle('Locality contrast before and under an artificial network penalty\nPositive favors local ingress; P0 retained with startup effects; +40 ms is the injected extra remote-path RTT')
    save(fig,a.campaign/'plots','locality-benefit-untreated-versus-tc20')
    print('Wrote two treatment comparison figures as SVG/PNG.')
if __name__=='__main__':main()
