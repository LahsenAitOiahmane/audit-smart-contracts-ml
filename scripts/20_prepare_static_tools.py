"""Prépare les exécutables Windows isolés utilisés par les diagnostics statiques.

Ne change ni PATH ni Java système. Archives officielles avec SHA-256 fixé.
Installer Slither via requirements-research.txt et SmartCheck par la commande indiquée.
"""
import hashlib
import json
import os
from pathlib import Path
import zipfile
import requests

ROOT=Path(__file__).resolve().parents[1]
ASSETS=[
 ('https://raw.githubusercontent.com/ethereum/solc-bin/gh-pages/windows-amd64/solc-windows-amd64-v0.8.19+commit.7dd6d404.exe',
  '.tools/solc/solc-windows-amd64-v0.8.19+commit.7dd6d404.exe','00d3b5ca64b097964ed6d70d9805a63fdd27113b07c1b2559dbfdd579f994508',None),
 ('https://raw.githubusercontent.com/ethereum/solc-bin/gh-pages/windows-amd64/solc-windows-amd64-v0.4.26+commit.4563c3fc.zip',
  '.tools/solc/solc-windows-amd64-v0.4.26+commit.4563c3fc.zip','8314b16303b1ae0eded0b2930a3f71c477e192ea7f37e3f4d01bf9e21ac4e505','.tools/solc/0.4.26'),
 ('https://github.com/adoptium/temurin8-binaries/releases/download/jdk8u514-b01/OpenJDK8U-jre_x64_windows_hotspot_8u514b01.zip',
  '.tools/jre8.zip','24c1162da5716dc261a57544a9a97ab302f5b3bd425ebea68769a39a29af3efe','.tools/jre8'),
]


def main():
    if os.name!='nt':raise SystemExit('Préparation Windows uniquement ; utiliser les distributions officielles de votre OS.')
    manifest=[]
    for url,relative,expected,extract in ASSETS:
        path=ROOT/relative;path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            partial=path.with_suffix(path.suffix+'.part')
            with requests.get(url,stream=True,timeout=(30,180)) as response:
                response.raise_for_status()
                with partial.open('wb') as stream:
                    for chunk in response.iter_content(1024*1024):stream.write(chunk)
            partial.replace(path)
        with path.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
        if actual!=expected:raise ValueError(f'Archive incompatible : {relative}')
        if extract:
            destination=(ROOT/extract).resolve();destination.mkdir(parents=True,exist_ok=True)
            with zipfile.ZipFile(path) as archive:
                for item in archive.infolist():
                    target=(destination/item.filename).resolve()
                    if not target.is_relative_to(destination):raise ValueError('Chemin ZIP hors dossier prévu')
                archive.extractall(destination)
        manifest.append({'url':url,'sha256':actual,'path':relative})
    (ROOT/'.tools/static_assets.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Exécutables isolés préparés. SmartCheck : npm install --prefix .tools/smartcheck @smartdec/smartcheck@2.0.1 --ignore-scripts')


if __name__=='__main__':main()
