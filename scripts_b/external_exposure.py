"""Heuristic external-interaction exposure for Solidity source cohorts."""
import re

from scripts_b.call_graph_features import feature_rows
from scripts_b.source_structure import remove_comments

DECLARATION = re.compile(r'\b(?:contract|interface)\s+([A-Za-z_]\w*)\b')
CALLBACK = re.compile(r'\b(?:_safeMint|_checkOnERC721Received|safeTransferFrom)\s*\(')
MEMBER_CALL = re.compile(r'\b([A-Za-z_]\w*)\s*\.\s*[A-Za-z_]\w*\s*(?:\(|\.\s*value\s*\()')


def exposure_rows(source: bytes):
    """Return (function, exposed) pairs; this is a syntax heuristic, not proof of reachability."""
    clean = remove_comments(source.decode('utf-8', 'replace'))
    types = set(DECLARATION.findall(clean))
    # Collect file-wide declarations to cover inherited contract state and local variables.
    # A same-named variable in another contract can therefore yield a false exposure.
    typed_names = set()
    for type_name in types:
        pattern = (r'\b' + re.escape(type_name) +
                   r'\s+(?:(?:constant|private|public|internal|external|immutable)\s+)*'
                   r'([A-Za-z_]\w*)\b')
        typed_names.update(re.findall(pattern, clean))
    result = []
    for fn, vector in feature_rows(source):
        body = remove_comments(fn.code).split('{', 1)[-1]
        typed_call = any(match.group(1) in typed_names for match in MEMBER_CALL.finditer(body))
        exposed = bool(vector[16] > 0 or CALLBACK.search(body) or typed_call)
        result.append((fn, exposed))
    return result
