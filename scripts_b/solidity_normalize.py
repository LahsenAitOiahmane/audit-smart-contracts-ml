"""Remove identifier spelling and comments for a source representation ablation."""
import re

from scripts_b.source_structure import remove_comments

KEYWORDS = set('''abstract address as assembly assert block break bytes call calldata
constructor continue contract delete delegatecall do else emit enum error event external
false fallback for function if immutable import in indexed interface internal is library
mapping memory modifier msg new nonReentrant onlyOwner override payable private public
pure receive require return returns revert selfdestruct send sender staticcall storage
string struct super this timestamp transfer true try tx type unchecked using var view
virtual while'''.split())


def normalize(source: str) -> str:
    text = remove_comments(source)
    text = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', ' STR ', text, flags=re.S)
    identifiers = {}
    output = []
    for token in re.findall(r'[A-Za-z_]\w*|0x[0-9a-fA-F]+|\d+|\S', text):
        if re.fullmatch(r'0x[0-9a-fA-F]+|\d+', token):
            output.append('NUM')
        elif re.fullmatch(r'[A-Za-z_]\w*', token) and token not in KEYWORDS and not re.fullmatch(r'u?int\d*|bytes\d*', token):
            output.append(identifiers.setdefault(token, f'V{len(identifiers)}'))
        else:
            output.append(token)
    return ' '.join(output)
