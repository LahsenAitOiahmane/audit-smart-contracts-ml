"""Diagnostic des prérequis d'analyse statique, sans assimiler une panne à un label négatif."""
import json
import hashlib
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts_b.protocols import save_json, fingerprint


def probe(command, timeout=30):
    start=time.perf_counter()
    try:
        process=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=timeout)
        return {'status':'ok' if process.returncode==0 else 'error','exit_code':process.returncode,
                'elapsed_s':time.perf_counter()-start,'stdout':process.stdout[-3000:],'stderr':process.stderr[-3000:]}
    except FileNotFoundError:return {'status':'unavailable','reason':'Executable absent'}
    except subprocess.TimeoutExpired:return {'status':'timeout','limit_s':timeout}


def main():
    result={'python':sys.version.split()[0],'slither':probe([sys.executable,'-m','slither','--version']),
            'mythril':probe(['myth','version']), 'java':probe(['java','-version'])}
    jar=ROOT/'.tools/smartcheck/node_modules/@smartdec/smartcheck/jdeploy-bundle/smartcheck-2.0-jar-with-dependencies.jar'
    sample=ROOT/'.tools/cgt/smartcheck_sample.sol'
    if jar.exists():
        with zipfile.ZipFile(jar) as archive:
            text=archive.read('solidity-rules.xml').decode('utf-8')
        rules=sorted(set(re.findall(r'SOLIDITY_[A-Z_]+',text)))
        result['smartcheck']={'package_version':'2.0.1','jar_sha256':fingerprint(jar),'rule_ids':rules,
                             'explicit_reentrancy_rule':'SOLIDITY_REENTRANCY' in rules}
        if sample.exists():
            isolated=list((ROOT/'.tools/jre8').glob('*/bin/java.exe'))
            java=str(isolated[0]) if isolated else 'java'
            result['smartcheck']['java_runtime']='isolated JRE 8' if isolated else 'system Java'
            execution=probe([java,'-jar',str(jar),'-p',str(sample)],timeout=60)
            raw_output=execution.pop('stdout','')
            execution['stdout_sha256']=hashlib.sha256(raw_output.encode()).hexdigest()
            execution['reported_rule_ids']=sorted(set(re.findall(r'ruleId:\s*(SOLIDITY_[A-Z0-9_]+)',raw_output)))
            result['smartcheck']['execution']=execution
    else:result['smartcheck']={'status':'unavailable','reason':'Installer @smartdec/smartcheck localement sous .tools/smartcheck'}
    result['interpretation']='Aucune précision/rappel entre outils ne peut être déduite de ce diagnostic. Un outil indisponible ne fournit pas un label sain.'
    save_json(ROOT/'experiments/static_prerequisites/diagnostic.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
