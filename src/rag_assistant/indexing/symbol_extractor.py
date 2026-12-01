import hashlib
import re

from pathlib import Path

import tree_sitter_python as ts_python
import tree_sitter_javascript as ts_javascript
import tree_sitter_typescript as ts_typescript

from tree_sitter import Language, Parser

from rag_assistant.indexing.symbol_models import (
    SymbolRecord,
    SymbolReference,
)


PARSERS = {
    "Python": lambda: Parser(Language(ts_python.language())),
    "JavaScript": lambda: Parser(Language(ts_javascript.language())),
    "React": lambda: Parser(Language(ts_javascript.language())),
    "TypeScript": lambda: Parser(Language(ts_typescript.language_typescript())),
    "React TypeScript": lambda: Parser(Language(ts_typescript.language_tsx())),
}

DEFINITION_TYPES = {
    "function_definition": "function",
    "function_declaration": "function",
    "generator_function_declaration": "function",
    "class_definition": "class",
    "class_declaration": "class",
    "abstract_class_declaration": "class",
    "method_definition": "method",
    "async_function_definition": "function",
}

ROUTE_METHODS = {
    "get", "post", "put", "patch", "delete",
    "options", "head", "all",
}


def _make_id(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _node_text(node, source: bytes) -> str:
    return source[node.start_byte:node.end_byte].decode(
        "utf-8",
        errors="replace",
    )


def _node_name(node, source: bytes) -> str | None:
    name_node = node.child_by_field_name("name")

    if name_node is not None:
        return _node_text(name_node, source)

    # Handle variable declarations:
    if node.parent is not None and node.parent.type == "variable_declarator":
        variable_name = node.parent.child_by_field_name("name")

        if variable_name is not None:
            return _node_text(variable_name, source)

    return None


def _get_route_details(node, source: bytes):
    """
    Detect common Express-style route registrations:
    app.get('/users', handler)
    router.post('/login', handler)
    """

    if node.type != "call_expression":
        return None

    function_node = node.child_by_field_name("function")

    if function_node is None:
        return None

    function_text = _node_text(function_node, source)

    method_match = re.search(
        r"\.([A-Za-z_$][\w$]*)$",
        function_text,
    )

    if not method_match:
        return None

    method = method_match.group(1).lower()

    if method not in ROUTE_METHODS and method != "route":
        return None

    arguments = node.child_by_field_name("arguments")

    if arguments is None:
        return None

    for argument in arguments.named_children:
        if argument.type in {"string", "template_string"}:
            route_path = _node_text(argument, source).strip("\"'`")

            return method.upper(), route_path

    return None


def extract_symbols(
    source: bytes,
    file_path: str,
    language: str,
    commit_sha: str,
):
    parser_factory = PARSERS.get(language)

    if parser_factory is None:
        return [], []

    parser = parser_factory()
    tree = parser.parse(source)

    if tree is None:
        return [], []

    symbols = []
    references = []

    definition_name_nodes = set()
    declaration_nodes = []

    def walk(node, class_context=None):

        current_class = class_context

        if node.type in {
            "class_definition",
            "class_declaration",
            "abstract_class_declaration",
        }:
            class_name = _node_name(node, source)

            if class_name:
                current_class = class_name

        # Extract function, class and method definitions.
        if node.type == "variable_declarator":

            value_node = node.child_by_field_name("value")
            name_node = node.child_by_field_name("name")

            if (
                value_node is not None
                and name_node is not None
                and value_node.type in {
                    "arrow_function",
                    "function_expression",
                }
            ):
                name = _node_text(name_node, source)

                symbol_id = _make_id(
                    f"{commit_sha}:{file_path}:"
                    f"{name}:{node.start_point.row}"
                )

                symbols.append(
                    SymbolRecord(
                        symbol_id=symbol_id,
                        name=name,
                        qualified_name=name,
                        symbol_type="function",
                        file_path=file_path,
                        language=language,
                        start_line=node.start_point.row + 1,
                        end_line=node.end_point.row + 1,
                        commit_sha=commit_sha,
                    )
                )

                definition_name_nodes.add(
                    (name_node.start_byte, name_node.end_byte)
                )
                
        # Extract route definitions.
        route_details = _get_route_details(node, source)

        if route_details:
            method, route_path = route_details

            route_name = f"{method} {route_path}"

            symbols.append(
                SymbolRecord(
                    symbol_id=_make_id(
                        f"{commit_sha}:{file_path}:"
                        f"route:{route_name}:{node.start_point.row}"
                    ),
                    name=route_name,
                    qualified_name=route_name,
                    symbol_type="route",
                    file_path=file_path,
                    language=language,
                    start_line=node.start_point.row + 1,
                    end_line=node.end_point.row + 1,
                    commit_sha=commit_sha,
                )
            )

        for child in node.named_children:
            walk(child, current_class)

    walk(tree.root_node)

    # Build references from function calls and identifier usages.
    for node in _walk_nodes(tree.root_node):

        if node.type == "call_expression":
            function_node = node.child_by_field_name("function")

            if function_node is not None:
                call_name = _node_text(function_node, source)

                references.append(
                    SymbolReference(
                        reference_id=_make_id(
                            f"{commit_sha}:{file_path}:"
                            f"call:{call_name}:{node.start_point.row}"
                        ),
                        symbol_name=call_name.split(".")[-1],
                        reference_type="function_call",
                        file_path=file_path,
                        language=language,
                        line_number=node.start_point.row + 1,
                        commit_sha=commit_sha,
                    )
                )

        elif node.type in {
            "call",
        }:
            # Python call expression.
            function_node = node.child_by_field_name("function")

            if function_node is not None:
                call_name = _node_text(function_node, source)

                references.append(
                    SymbolReference(
                        reference_id=_make_id(
                            f"{commit_sha}:{file_path}:"
                            f"call:{call_name}:{node.start_point.row}"
                        ),
                        symbol_name=call_name.split(".")[-1],
                        reference_type="function_call",
                        file_path=file_path,
                        language=language,
                        line_number=node.start_point.row + 1,
                        commit_sha=commit_sha,
                    )
                )

        elif node.type == "identifier":
            position = (node.start_byte, node.end_byte)

            if position in definition_name_nodes:
                continue

            if node.parent and node.parent.type in {
                "call_expression",
                "call",
                "member_expression",
                "attribute",
                "property_identifier",
            }:
                continue

            identifier = _node_text(node, source)

            references.append(
                SymbolReference(
                    reference_id=_make_id(
                        f"{commit_sha}:{file_path}:"
                        f"identifier:{identifier}:{node.start_point.row}"
                    ),
                    symbol_name=identifier,
                    reference_type="identifier_usage",
                    file_path=file_path,
                    language=language,
                    line_number=node.start_point.row + 1,
                    commit_sha=commit_sha,
                )
            )

    # Resolve references against symbols from this file.
    symbols_by_name = {}

    for symbol in symbols:
        symbols_by_name.setdefault(symbol.name, []).append(symbol)

    for reference in references:
        matches = symbols_by_name.get(reference.symbol_name, [])

        if len(matches) == 1:
            reference.resolved_symbol_id = matches[0].symbol_id

    return symbols, references


def _walk_nodes(root):
    """
    Yield every syntax-tree node.
    """
    stack = [root]

    while stack:
        node = stack.pop()
        yield node
        stack.extend(reversed(node.named_children))
