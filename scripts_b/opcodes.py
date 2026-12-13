"""Extraction des noms avec la table pyevmasm 0.2.3 utilisée par le dataset.

Les opérandes ne sont pas nécessaires : éviter de construire un objet par instruction.
Un PUSH incomplet arrête le décodage, comme disassemble_all.
"""
from functools import lru_cache
import pyevmasm


@lru_cache(maxsize=1)
def instruction_names():
    table = []
    for value in range(256):
        ins = pyevmasm.disassemble_one(bytes([value]) + bytes(32))
        table.append((ins.name, ins.size))
    return table


def opcode_names(raw):
    table = instruction_names()
    result, pos = [], 0
    while pos < len(raw):
        name, size = table[raw[pos]]
        if pos + size > len(raw):
            break
        result.append(name)
        pos += size
    return result
