"""Freeze identified cohorts and PF variations before running new reconstruction."""
from lab import *
import re
def rescale(text):
    # Append deterministic modules after the nominal event path, before TreeWriter.
    finder=re.search(r'module FastJetFinder FastJetFinder \{.*?\n\}',text,re.S)[0]
    jec=re.search(r'module EnergyScale JetEnergyScale \{.*?\n\}',text,re.S)[0]
    commands=[];data=[];branches=[]
    for name,factor,component in [('UniformUp',1.025,'EFlowMerger/eflow'),('UniformDown',.975,'EFlowMerger/eflow'),
                                  ('NeutralUp',1.025,'HCal/eflowNeutralHadrons'),('NeutralDown',.975,'HCal/eflowNeutralHadrons')]:
        commands.append('Scale'+name)
        data.append('module EnergyScale Scale%s {\n  set InputArray %s\n  set OutputArray shifted\n  set ScaleFormula {%s}\n}'%(name,component,factor))
        source='Scale'+name+'/shifted'
        if name.startswith('Neutral'):
            commands.append('Merge'+name)
            data.append('module Merger Merge%s {\n  add InputArray HCal/eflowTracks\n  add InputArray ECal/eflowPhotons\n  add InputArray %s\n  set OutputArray eflow\n}'%(name,source))
            source='Merge'+name+'/eflow'
        commands+=['Cluster'+name,'Calibrate'+name]
        data.append(finder.replace('FastJetFinder FastJetFinder','FastJetFinder Cluster'+name).replace('EFlowMerger/eflow',source))
        data.append(jec.replace(' JetEnergyScale ',' Calibrate'+name+' ').replace('FastJetFinder/jets','Cluster'+name+'/jets'))
        branches.append('  add Branch Calibrate%s/jets %s Jet'%(name,name))
    assert text.count('\n  TreeWriter\n')==1
    return (text.replace('\n  TreeWriter\n','\n  '+'\n  '.join(commands)+'\n  TreeWriter\n')
             .replace('module TreeWriter TreeWriter {','\n\n'.join(data)+'\n\nmodule TreeWriter TreeWriter {')
             .replace('  add Branch JetEnergyScale/jets Jet Jet','  add Branch JetEnergyScale/jets Jet Jet\n'+'\n'.join(branches)))
def write_fixed(f,s):
    b=s.encode()
    if f.exists() and f.read_bytes()!=b:raise ValueError(f'plan already frozen: {f}')
    f.write_bytes(b)
if __name__=='__main__':
    plans=out/'plans';plans.mkdir(exist_ok=True)
    cc=release/'simulation/run2_cms/card_cms_prod.tcl'
    text=cc.read_text(encoding='utf8')
    write_fixed(plans/'PF_scales.tcl',rescale(text))
    back=[]
    for z in (prior/'run2.jobs').read_text().splitlines():
        lab,channel,n,seed,d1,cut,win,d2,crn=z.split()
        if (lab.startswith('nom') and crn=='1') or lab.startswith(('r1_','zw210_','zw180w_')):
            back.append(' '.join([lab,channel,n,seed,d1,cut,win,'0','pf']))
    write_fixed(plans/'variation.jobs','\n'.join(back)+'\n')
    alljobs=[]
    for block in range(20):
        tasks=[]
        for cut in (180,210):
            for stream,channel,n,parts in [('sim','monash',3000,12),('bg','monash',4100,4),('zw','zw',1500,2),('ref','monash',3200,1)]:
                for shard in range(parts):
                    j=len(alljobs)+len(tasks)
                    uid=f'r{block:02}_{cut}_{stream}_{shard:02}'
                    d2=32000001+j if stream=='sim' else 0
                    tasks.append(f'{uid} {channel} {n} {12000001+j} {22000001+j} {cut} window {d2} nominal')
        alljobs.extend(tasks)
    assert len(alljobs)==760
    write_fixed(plans/'independent.jobs','\n'.join(alljobs)+'\n')
    write_fixed(plans/'validation.jobs',back[0]+'\n'+back[-1]+'\n')
    print(len(back),len(alljobs),sha(plans/'independent.jobs'))
