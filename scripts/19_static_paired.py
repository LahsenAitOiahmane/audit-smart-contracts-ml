"""Diagnostic apparié Slither/SmartCheck sur SWC-104, sources CGT compatibles 0.4.26.

Échantillon exploratoire à quotas. Les erreurs/versions incompatibles sont comptées,
jamais transformées en labels négatifs. Les sources restent dans le cache local.
"""
import hashlib
import io
import json
import re
import subprocess
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import pandas as pd
import requests
from scripts_b.protocols import binary_metrics, save_json, fingerprint

REVISION='f8cd72cf7fbbfebc809c454667eee271706a4b2b'
BASE=f'https://raw.githubusercontent.com/gsalzer/cgt/{REVISION}/'


def execute(command,timeout=60):
    start=time.perf_counter()
    try:
        p=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=timeout)
        return p.returncode,p.stdout,p.stderr,time.perf_counter()-start
    except subprocess.TimeoutExpired:return None,'','timeout',time.perf_counter()-start


def main():
    cache=ROOT/'.tools/static_paired';cache.mkdir(exist_ok=True)
    out=ROOT/'experiments/static_paired_v3';out.mkdir(parents=True,exist_ok=True)
    solc=ROOT/'.tools/solc/0.4.26/solc.exe'
    java=next((ROOT/'.tools/jre8').glob('*/bin/java.exe'))
    jar=ROOT/'.tools/smartcheck/node_modules/@smartdec/smartcheck/jdeploy-bundle/smartcheck-2.0-jar-with-dependencies.jar'
    r=requests.get(BASE+'consolidated.csv',timeout=60);r.raise_for_status();df=pd.read_csv(io.StringIO(r.text),sep=';')
    df=df[(df.swc==104)&df.fp_sol.notna()];conflicts=df.groupby('fp_sol').property_holds.nunique()
    df=df[~df.fp_sol.isin(conflicts[conflicts>1].index)]
    df=df.sort_values(['fp_sol','dataset','id']).drop_duplicates('fp_sol').sample(frac=1,random_state=42)
    rows=[];seen={'t':0,'f':0};attempts=0;version_excluded=0
    for row in df.itertuples(index=False):
        if seen[row.property_holds]>=8:continue
        source=cache/f'{row.fp_sol}.sol'
        if not source.exists():
            r=requests.get(BASE+f'source/{row.fp_sol}.sol',timeout=60);r.raise_for_status();source.write_text(r.text,encoding='utf-8')
        text=source.read_text(encoding='utf-8');pragma=re.search(r'pragma\s+solidity\s+([^;]+);',text)
        if not pragma or not re.fullmatch(r'\s*\^0\.4\.\d+\s*',pragma.group(1)) or re.search(r'^\s*import\b',text,re.M):
            version_excluded+=1;continue
        attempts+=1;target=cache/f'{row.fp_sol}.json';target.unlink(missing_ok=True)
        code,stdout,stderr,elapsed=execute([sys.executable,'-m','slither',str(source),'--solc',str(solc),'--json',str(target),
                                         '--detect','unchecked-lowlevel,unchecked-send,unchecked-transfer'])
        data=json.loads(target.read_text(encoding='utf-8')) if target.exists() else {}
        slither_ok=bool(data.get('success',False));signal=bool(data.get('results',{}).get('detectors',[])) if slither_ok else None
        sc_code,sc_out,sc_error,sc_elapsed=execute([str(java),'-jar',str(jar),'-p',str(source)])
        parse_error=bool(re.search(r'Exception|line \d+:\d+.*(?:mismatched|extraneous|missing|no viable)',sc_error))
        smartcheck_ok=sc_code==0 and not parse_error
        smartcheck_signal=bool(re.search(r'ruleId:\s*SOLIDITY_UNCHECKED_CALL\b',sc_out)) if smartcheck_ok else None
        (cache/f'{row.fp_sol}.smartcheck.txt').write_text(sc_out+'\n'+sc_error,encoding='utf-8')
        rows.append({'source_hash':row.fp_sol,'dataset':row.dataset,'source_id':row.id,'label_unchecked':int(row.property_holds=='t'),
                     'slither_success':slither_ok,'slither_signal':signal,'slither_time_s':elapsed,
                     'smartcheck_success':smartcheck_ok,'smartcheck_signal':smartcheck_signal,'smartcheck_time_s':sc_elapsed})
        if slither_ok and smartcheck_ok:seen[row.property_holds]+=1
        print(f'Tentative {attempts}, paires valides {sum(seen.values())}/16',flush=True)
        if min(seen.values())>=8 or attempts>=32:break
    frame=pd.DataFrame(rows);frame.to_csv(out/'results.csv',index=False)
    paired=frame[frame.slither_success & frame.smartcheck_success];metrics={}
    for name in ['slither','smartcheck']:
        success=frame[frame[f'{name}_success']]
        metrics[name]={'success':len(success),'attempts':len(frame),'paired':binary_metrics(paired.label_unchecked,paired[f'{name}_signal'].astype(float).to_numpy(),.5) if len(paired) else None,
                       'mean_end_to_end_time_s_on_paired':float(paired[f'{name}_time_s'].mean())}
    save_json(out/'summary.json',{'cgt_revision':REVISION,'target':'SWC-104','compiler':'0.4.26','source_selection':'^0.4.x sans imports ; au plus 8 paires par label',
        'version_or_import_excluded':version_excluded, 'cpu_isolation_verified':False,
        'tool_artifact_sha256':{'solc':fingerprint(solc),'smartcheck':fingerprint(jar)},'metrics':metrics,
        'limitations':['Petit échantillon de compatibilité, non représentatif.',
                       'Labels CGT au niveau contrat, analyse au niveau fichier : agrégation imparfaite.',
                       'Définitions des règles unchecked non identiques.',
                       'Temps bout en bout, incluant lancement de Python/Java et compilation Slither.',
                       'Isolation CPU non vérifiée ; les temps ne constituent pas un benchmark de performance isolé.',
                       'Corpus de benchmarks historiques potentiellement connu des outils ; pas une évaluation aveugle.']})
    print(json.dumps(metrics,indent=2),flush=True)


if __name__=='__main__':main()
