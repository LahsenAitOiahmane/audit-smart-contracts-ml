"""Extract named Solidity functions for research cohorts without compiling sources."""
from dataclasses import dataclass

from tree_sitter import Language, Parser
import tree_sitter_solidity


@dataclass(frozen=True)
class FunctionSource:
    contract: str
    name: str
    code: str
    state_declarations: str
    start_line: int


def extract_functions(source: bytes) -> list[FunctionSource]:
    parser = Parser(Language(tree_sitter_solidity.language()))
    root = parser.parse(source).root_node
    functions = []
    for contract in root.named_children:
        if contract.type not in {'contract_declaration', 'library_declaration',
                                 'interface_declaration'}:
            continue
        name = contract.child_by_field_name('name')
        body = next((n for n in contract.named_children if n.type == 'contract_body'), None)
        if name is None or body is None:
            continue
        contract_name = source[name.start_byte:name.end_byte].decode('utf-8', 'replace')
        state = '\n'.join(source[n.start_byte:n.end_byte].decode('utf-8', 'replace')
                          for n in body.named_children if n.type == 'state_variable_declaration')
        for node in body.named_children:
            if node.type not in {'function_definition', 'fallback_receive_definition'} or node.has_error:
                continue
            name_node = node.child_by_field_name('name')
            if name_node is None and node.type != 'fallback_receive_definition':
                continue
            function_name = (source[name_node.start_byte:name_node.end_byte].decode('utf-8', 'replace')
                             if name_node is not None else
                             'receive' if source[node.start_byte:node.end_byte].lstrip().startswith(b'receive')
                             else 'fallback')
            functions.append(FunctionSource(
                contract=contract_name, name=function_name,
                code=source[node.start_byte:node.end_byte].decode('utf-8', 'replace'),
                state_declarations=state, start_line=node.start_point.row + 1))
    return functions


def match_function(functions: list[FunctionSource], label_name: str,
                   require_contract: bool) -> tuple[FunctionSource | None, str]:
    parts = label_name.strip().rsplit('.', 1)
    if require_contract and len(parts) != 2:
        return None, 'label_without_contract'
    wanted_name = parts[-1].casefold()
    wanted_contract = parts[0].casefold() if require_contract else None
    matches = [fn for fn in functions if fn.name.casefold() == wanted_name and
               (wanted_contract is None or fn.contract.casefold() == wanted_contract)]
    if len(matches) != 1:
        return None, 'function_not_found' if not matches else 'ambiguous_function'
    return matches[0], ''
