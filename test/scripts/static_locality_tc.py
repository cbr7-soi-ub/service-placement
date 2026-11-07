#!/usr/bin/env python3
"""Explicit apply/inspect/remove of campaign-owned pod eth0 netem (not a workload runner)."""
import argparse
import json
import subprocess
from pathlib import Path

HANDLE='7a10:'

def kub(args):
    return subprocess.check_output(['kubectl',*args],text=True,timeout=30)

def tc(t,*args):
    return kub(['-n',t['namespace'],'exec',t['pod'],'-c',t['container'],'--','tc',*args])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['apply','inspect','remove']);p.add_argument('--journal',type=Path,required=True);a=p.parse_args()
    if a.action=='apply':
        if a.journal.exists():raise RuntimeError('journal exists; refusing overwrite')
        serving=json.loads(kub(['-n','services','get','pods','-l','app=vllm-edge-inference','-o','json']))['items']
        if len(serving)!=1:raise RuntimeError('requires exactly one serving pod')
        s=serving[0];targets=[];ingresses=[]
        for node in ('gnb-2','gnb-3'):
            q=json.loads(kub(['-n','open5gs','get','pod','upf-'+node+'-0','-o','json']))
            ingresses.append({'namespace':'open5gs','pod':q['metadata']['name'],'uid':q['metadata']['uid'],'container':'upf','node':q['spec']['nodeName'],'ip':q['status']['podIP']})
        backend={'namespace':'services','pod':s['metadata']['name'],'uid':s['metadata']['uid'],'container':'vllm-serve','node':s['spec']['nodeName'],'ip':s['status']['podIP']}
        for t in ingresses:
            if t['node']!=backend['node']:
                t['matches']=[['dst_ip',backend['ip'],'ip_proto','tcp','dst_port','8000']];targets.append(t)
        backend['matches']=[['dst_ip',t['ip'],'ip_proto','tcp','src_port','8000'] for t in ingresses if t['node']!=backend['node']];targets.append(backend)
        for t in targets:
            t['before']=json.loads(tc(t,'-j','qdisc','show','dev','eth0'))
            if len(t['before'])!=1 or t['before'][0]['kind']!='noqueue':raise RuntimeError('nontrivial qdisc: '+t['pod'])
            if json.loads(tc(t,'-j','filter','show','dev','eth0')):raise RuntimeError('existing filters')
            t['owned']=False
        a.journal.write_text(json.dumps(targets,indent=2))
        for t in targets:
            tc(t,'qdisc','add','dev','eth0','root','handle',HANDLE,'prio','bands','3','priomap',*(['0']*16))
            t['owned']=True;a.journal.write_text(json.dumps(targets,indent=2))
            tc(t,'qdisc','add','dev','eth0','parent','7a10:3','handle','7a20:','netem','delay','20ms','limit','10000')
            for i,m in enumerate(t['matches'],1):tc(t,'filter','add','dev','eth0','protocol','ip','parent',HANDLE,'pref',str(i),'flower',*m,'classid','7a10:3')
        print(json.dumps(targets,indent=2))
    else:
        targets=json.loads(a.journal.read_text())
        for t in targets:
            q=json.loads(kub(['-n',t['namespace'],'get','pod',t['pod'],'-o','json']))
            if q['metadata']['uid']!=t['uid']:raise RuntimeError('pod identity changed')
            current=json.loads(tc(t,'-j','qdisc','show','dev','eth0'))
            print(t['pod'],tc(t,'-s','-j','qdisc','show','dev','eth0'),tc(t,'-s','-j','filter','show','dev','eth0','parent',HANDLE))
            if a.action=='remove' and t['owned']:
                if not any(x['handle']==HANDLE and x['kind']=='prio' for x in current):raise RuntimeError('owned root not found')
                tc(t,'qdisc','del','dev','eth0','root','handle',HANDLE)
                after=json.loads(tc(t,'-j','qdisc','show','dev','eth0'))
                if len(after)!=1 or after[0]['kind']!='noqueue':raise RuntimeError('unexpected restored qdisc')
                t['owned']=False;a.journal.write_text(json.dumps(targets,indent=2))
        if a.action=='remove':print('Removed owned roots; all affected eth0 interfaces restored to noqueue.')
if __name__=='__main__':main()
