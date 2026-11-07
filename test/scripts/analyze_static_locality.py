#!/usr/bin/env python3
"""Analyze retained static-locality requests; no workload or cluster mutations."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NODES = ('core-5g', 'gnb-2', 'gnb-3')
SITES = ('gnb-2', 'gnb-3')
RATIOS = ('7:1', '6:2', '4:4', '2:6', '1:7')
COLORS = ('#0072B2', '#D55E00')

def pct(v, p=.9):
    v = sorted(v)
    if not v: return None
    x = (len(v)-1)*p; i = int(x)
    return v[i]+(v[min(i+1,len(v)-1)]-v[i])*(x-i)

def load(path):
    with path.open() as f: return [json.loads(x) for x in f if x.strip()]

def save(fig, out, name):
    for ext in ('svg','png'): fig.savefig(out/(name+'.'+ext), dpi=150, bbox_inches='tight')
    plt.close(fig)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--campaign',type=Path,required=True)
    root=ap.parse_args().campaign;out=root/'plots'/'request-analysis';out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'svg.fonttype':'none'})
    groups={};table=[];failures=[]
    for node in NODES:
        for i in range(5):
            d=root/'phases'/(node.replace('-','_')+'_p'+str(i))
            paths=list(d.glob('requests_*.jsonl'))
            if len(paths)!=1: raise ValueError(f'{d}: ambiguous request journal')
            measured=[r for r in load(paths[0]) if r.get('phase')=='single_split' and not r.get('is_warmup')]
            for site in SITES:
                rows=[r for r in measured if r['target_gnb']==site];valid=[r for r in rows if r.get('success')]
                timed=[r for r in valid if r.get('server_ttft_ms',0)>0 and r.get('server_gen_ms',0)>0 and r.get('server_queue_ms',-1)>=0]
                residual=[r['rtt_ms']-r['server_ttft_ms']-r['server_queue_ms']-r['server_gen_ms'] for r in timed]
                s={'node':node,'phase':i,'ratio':RATIOS[i],'ingress':site,'attempts':len(rows),'valid':len(valid),'failed':len(rows)-len(valid),'timed':len(timed),
                   'rtt_p90_ms':pct([r['rtt_ms'] for r in valid]),'ttft_p90_ms':pct([r['ttft_ms'] for r in valid]),
                   'ttft_median_ms':median([r['ttft_ms'] for r in valid]),
                   'queue_mean_ms':mean([r['server_queue_ms'] for r in timed]),'reported_first_token_mean_ms':mean([r['server_ttft_ms'] for r in timed]),
                   'decode_mean_ms':mean([r['server_gen_ms'] for r in timed]),'residual_median_ms':median(residual),'negative_residuals':sum(x<0 for x in residual)}
                groups[node,i,site]=s;table.append(s)
                failures.extend({'node':node,'phase':i,'ingress':site,'type':r.get('failure_type'),'error':r.get('error_msg')} for r in rows if not r.get('success'))
    with (out/'per-ingress.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    (out/'failures.json').write_text(json.dumps(failures,indent=2)+'\n')
    fields=(('rtt_p90_ms','Client response p90 (valid requests)'),('ttft_p90_ms','Client TTFT p90 (valid requests)'),('queue_mean_ms','Reported queue time (mean)'),('reported_first_token_mean_ms','Reported server first-token time (mean)'),('decode_mean_ms','Reported generation time (mean)'),('residual_median_ms','Arithmetic timing residual (median; NOT pure network)'))
    fig,axes=plt.subplots(6,3,figsize=(16,20),layout='constrained')
    for col,node in enumerate(NODES):
        for row,(field,title) in enumerate(fields):
            ax=axes[row,col]
            for site,color,mark in zip(SITES,COLORS,('o','s')):
                ax.plot(range(5),[groups[node,i,site][field] for i in range(5)],color=color,marker=mark,label=site)
            ax.set(title=f'{node}\n{title}',ylabel='ms',xticks=range(5),xticklabels=RATIOS);ax.grid(alpha=.2)
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(bottom=ymin, top=ymax + max(0.5, (ymax - ymin) * 0.12))
            ax.title.set_fontsize(9)
    legend_handles = [plt.Line2D([0], [0], color=c, marker=m, linewidth=1.8, label=f'Ingress {s}') for s, c, m in zip(SITES, COLORS, ('o', 's'))]
    fig.legend(legend_handles, [f'Ingress {s}' for s in SITES], loc='outside lower center', ncol=2, frameon=True, facecolor='#ffffff', edgecolor='#cbd5e1', framealpha=0.95, fontsize=10.5)
    fig.suptitle('Same backend, different ingress | each point is one 120-second, eight-UE phase\nP0 retains startup effects; all timings below are valid-response conditioned')
    save(fig,out,'per-ingress-timing')
    differences=[]
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
    for ax,(field,title) in zip(axes,(('ttft_median_ms','Median client TTFT'),('rtt_p90_ms','Client response p90'),('residual_median_ms','Median arithmetic residual'))):
        for node,color,mark in zip(('gnb-2','gnb-3'),COLORS,('o','s')):
            remote=next(s for s in SITES if s!=node)
            values=[groups[node,i,remote][field]-groups[node,i,node][field] for i in range(5)]
            ax.plot(range(5),values,color=color,marker=mark,label=f'Backend {node}')
            for i,v in enumerate(values):differences.append({'node':node,'phase':i,'metric':field,'remote_minus_local_ms':v})
        ax.axhline(0,color='#777777',linestyle='--');ax.set(title=title,ylabel='Remote minus local (ms)',xticks=range(5),xticklabels=RATIOS);ax.grid(alpha=.2)
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(bottom=ymin - (ymax - ymin) * 0.08, top=ymax + (ymax - ymin) * 0.12)
    legend_handles2 = [plt.Line2D([0], [0], color=c, marker=m, linewidth=1.8, label=f'Backend {n}') for n, c, m in zip(('gnb-2', 'gnb-3'), COLORS, ('o', 's'))]
    fig.legend(legend_handles2, [f'Backend {n}' for n in ('gnb-2', 'gnb-3')], loc='outside lower center', ncol=2, frameon=True, facecolor='#ffffff', edgecolor='#cbd5e1', framealpha=0.95, fontsize=10.5)
    fig.suptitle('Within-backend locality contrast | positive favors local ingress; negative favors remote\nNo confidence intervals: one sequential phase per cell, requests are not independent replicates')
    save(fig,out,'local-versus-remote')
    (out/'contrasts.json').write_text(json.dumps(differences,indent=2)+'\n')
    steady=[r['remote_minus_local_ms'] for r in differences if r['metric']=='ttft_median_ms' and r['phase']>0]
    consistent=all(x>0 for x in steady)
    finding=('Local ingress has lower median client TTFT in every P1–P4 edge-backend cell in this run.'
             if consistent else 'These retained requests do not show a consistent local-ingress median TTFT advantage across P1–P4.')
    finding+=f' Remote-minus-local differences span {min(steady):.2f} to {max(steady):.2f} ms. These are descriptive single-run contrasts, not evidence of controller superiority or independent experiment replication.'
    lines=['# Request-level static locality analysis','', '## Conclusion','',
      finding,'',
      '## Design and exclusions','',
      'Three fixed serving nodes, identical five distributions of eight closed-loop UEs, 120 seconds each. Core, gnb-2 and gnb-3 ran sequentially in that fixed order. Only `single_split` non-warmup attempts enter this analysis. Failures remain counted separately; latency percentiles are conditioned on valid responses. P0 is retained and labelled startup-affected, not silently discarded. Unequal per-ingress counts arise from the UE ratios and service durations. Requests share queues, caches and connections and are not independent experiment replicates.','',
      '## Within-backend contrasts','',
      'Remote minus local: positive means local was faster. This compares ingress sites, not a controlled change of backend for an identical individual request.','',
      '| Backend | Ratio | Local valid n | Remote valid n | Median TTFT difference ms | Response p90 difference ms | Residual median difference ms |','|---|---|---:|---:|---:|---:|---:|']
    for node in ('gnb-2','gnb-3'):
        other=next(s for s in SITES if s!=node)
        for i in range(5):
            a=groups[node,i,node];b=groups[node,i,other]
            lines.append(f'| {node} | {RATIOS[i]} | {a["valid"]} | {b["valid"]} | {b["ttft_median_ms"]-a["ttft_median_ms"]:.2f} | {b["rtt_p90_ms"]-a["rtt_p90_ms"]:.2f} | {b["residual_median_ms"]-a["residual_median_ms"]:.2f} |')
    lines+=['','## Timing semantics and limits','',
      'The runner copies `server_ttft_ms`, `server_queue_ms` and `server_gen_ms` from the SSE `metrics` object. Here they are plotted as **reported metrics**, not asserted to be disjoint physical stages. The residual is exactly RTT minus those three reported fields; it is an arithmetic diagnostic, not a network measurement. Their exact computation/overlap was not established from the installed serving module during this analysis, so do not infer pure transport latency or causal network savings from the residual. Negative residual counts are retained in per-ingress.csv. ICMP in the original campaign targets UE-to-ingress, not ingress-to-backend.','',
      f'Timing coverage: {sum(r["timed"] for r in table)} of {sum(r["valid"] for r in table)} valid measured responses. Failed attempts: {sum(r["failed"] for r in table)} of {sum(r["attempts"] for r in table)} measured attempts. Failure details are in plots/request-analysis/failures.json.','',
      '## Research implications','',
      'Read the signed contrast table and figure alongside the campaign treatment description. Positive remote-minus-local differences favor local ingress. A controlled, verified network penalty can demonstrate conditional locality benefits, but cannot establish a benefit on the original untreated network.','',
      'Aggregate p90 crossing alone does not identify locality: it mixes ingress distributions, queue/cache state and node execution. Equal 4:4 allocation does not require equal backend p90; percentile mixtures are not averages. Backend generation differences are visible in the timing figure and can mask or outweigh small path effects. This analysis cannot prove locality is irrelevant or that backend compute is the sole cause.','',
      'Repeat static controls in randomized/counterbalanced order if a causal, generalizable locality claim is required. Do not tune placement weights solely to manufacture a crossover. Compare any measured savings against the already observed 50–60-second replacement cost before proposing relocation.','',
      '## Reproduction and artifacts','',
      '`python3 test/scripts/analyze_static_locality.py --campaign PATH`','',
      'Figures: plots/request-analysis/per-ingress-timing.{svg,png} and local-versus-remote.{svg,png}. Numeric sources: per-ingress.csv and contrasts.json. This analysis script performs no new load, configuration change or deletion of raw evidence.']
    (root/'LOCALITY_ANALYSIS.md').write_text('\n'.join(lines)+'\n')
    print('Wrote LOCALITY_ANALYSIS.md, 30 per-ingress cells, contrast data and two figures (SVG/PNG).')
    for node in ('gnb-2','gnb-3'):
        ds=[r['remote_minus_local_ms'] for r in differences if r['node']==node and r['metric']=='ttft_median_ms' and r['phase']>0]
        print(node,'P1-P4 median TTFT remote-minus-local range',min(ds),max(ds))
if __name__=='__main__':main()
