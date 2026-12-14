"""Screen a Solidity source file for external-call-before-mapping-write patterns."""
import argparse
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts_b.source_structure import screen_source


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('solidity_file',type=Path)
    args=parser.parse_args()
    result=screen_source(args.solidity_file.read_text(encoding='utf-8'))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
