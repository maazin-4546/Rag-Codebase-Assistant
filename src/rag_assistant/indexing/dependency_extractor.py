import re
from pathlib import PurePosixPath

from tree_sitter import Language, Parser
import tree_sitter_python
import tree_sitter_javascript
import tree_sitter_typescript

from rag_assistant.indexing.dependency_models import DependencyEdge


PARSERS = {
    "python": Parser(Language(tree_sitter_python.language())),
    "javascript": Parser(Language(tree_sitter_javascript.language())),
    "react": Parser(Language(tree_sitter_javascript.language())),
    "typescript": Parser(Language(tree_sitter_typescript.language_typescript())),
    "react-typescript": Parser(Language(tree_sitter_typescript.language_tsx())),
}


def _node_text(node, source_bytes: bytes) -> str:
    if node is None:
        return ""

    return source_bytes[node.start_byte:node.end_byte].decode(
        "utf-8",
        errors="replace"
    )


def _walk_nodes(node):
    yield node

    for child in node.children:
        yield from _walk_nodes(child)


def _get_call_name(function_node, source_bytes: bytes) -> str:
    if function_node is None:
        return ""

    if function_node.type == "identifier":
        return _node_text(function_node, source_bytes)

    if function_node.type in {
        "member_expression",
        "attribute",
    }:
        property_node = function_node.child_by_field_name("property")

        if property_node:
            return _node_text(property_node, source_bytes)

        return _node_text(function_node, source_bytes).split(".")[-1]

    return _node_text(function_node, source_bytes)


def _extract_imports(root_node, source_bytes: bytes, language: str):
    imports = []

    for node in _walk_nodes(root_node):
        import_text = _node_text(node, source_bytes)

        if language == "python":
            if node.type == "import_statement":
                # Example: import app.services.user
                # Example: import app.models as models
                match = re.match(r"\s*import\s+(.+)", import_text)

                if match:
                    for item in match.group(1).split(","):
                        module_name = item.strip().split(" as ")[0].strip()

                        if module_name:
                            imports.append({
                                "target": module_name,
                                "line_number": node.start_point.row + 1,
                            })

            elif node.type == "import_from_statement":
                # Example: from app.services.user import get_user
                match = re.match(
                    r"\s*from\s+([.\w]+)\s+import\b",
                    import_text,
                )

                if match:
                    imports.append({
                        "target": match.group(1),
                        "line_number": node.start_point.row + 1,
                    })

        elif language in {
            "javascript",
            "react",
            "typescript",
            "react-typescript",
        }:
            if node.type == "import_statement":
                # Example: import userService from "./userService"
                match = re.search(
                    r"""["']([^"']+)["']""",
                    import_text,
                )

                if match:
                    imports.append({
                        "target": match.group(1),
                        "line_number": node.start_point.row + 1,
                    })

    return imports


def _extract_calls(root_node, source_bytes: bytes):
    calls = []

    for node in _walk_nodes(root_node):
        if node.type == "call_expression":
            function_node = node.child_by_field_name("function")
            call_name = _get_call_name(function_node, source_bytes)

            if call_name:
                calls.append({
                    "target": call_name,
                    "line_number": node.start_point.row + 1,
                    "node": node,
                })

        elif node.type == "call":
            # Python function calls
            function_node = node.child_by_field_name("function")
            call_name = _get_call_name(function_node, source_bytes)

            if call_name:
                calls.append({
                    "target": call_name,
                    "line_number": node.start_point.row + 1,
                    "node": node,
                })

    return calls


def _extract_route_handlers(root_node, source_bytes: bytes):
    route_dependencies = []

    route_methods = {
        "get",
        "post",
        "put",
        "patch",
        "delete",
        "options",
        "head",
        "all",
    }

    for node in _walk_nodes(root_node):
        if node.type != "call_expression":
            continue

        function_node = node.child_by_field_name("function")
        method_name = _get_call_name(function_node, source_bytes)

        if method_name.lower() not in route_methods:
            continue

        arguments_node = node.child_by_field_name("arguments")

        if arguments_node is None:
            continue

        arguments = [
            child
            for child in arguments_node.named_children
        ]

        # The first argument is generally the route path.
        # The remaining arguments may contain middleware and handlers.
        for argument in arguments[1:]:
            if argument.type == "identifier":
                route_dependencies.append({
                    "target": _node_text(argument, source_bytes),
                    "line_number": node.start_point.row + 1,
                })

    return route_dependencies


def _resolve_import_target(
    import_target: str,
    source_file: str,
    repository_files: set[str],
    language: str,
):
    source_path = PurePosixPath(source_file)

    if language in {"javascript", "react", "typescript", "react-typescript"}:
        if not import_target.startswith("."):
            return None

        base_path = source_path.parent / import_target

        candidates = [
            str(base_path),
            str(base_path) + ".js",
            str(base_path) + ".jsx",
            str(base_path) + ".ts",
            str(base_path) + ".tsx",
            str(base_path) + "/index.js",
            str(base_path) + "/index.jsx",
            str(base_path) + "/index.ts",
            str(base_path) + "/index.tsx",
        ]

    elif language == "python":
        module_path = import_target.replace(".", "/").strip("/")

        if import_target.startswith("."):
            return None

        candidates = [
            module_path + ".py",
            module_path + "/__init__.py",
        ]

    else:
        return None

    for candidate in candidates:
        normalized = str(PurePosixPath(candidate))

        if normalized in repository_files:
            return normalized

    return None


def extract_dependencies(
    source: bytes,
    file_path: str,
    language: str,
    commit_sha: str,
    repository_files: set[str],
):
    parser = PARSERS.get(language)

    if parser is None:
        return []

    tree = parser.parse(source)
    root_node = tree.root_node

    edges = []

    # 1. Extract module imports.
    for imported in _extract_imports(root_node, source, language):
        target_file = _resolve_import_target(
            imported["target"],
            file_path,
            repository_files,
            language,
        )

        edges.append(
            DependencyEdge(
                source_file=file_path,
                target=imported["target"],
                relation_type="IMPORTS",
                line_number=imported["line_number"],
                commit_sha=commit_sha,
                target_file=target_file,
                resolved=target_file is not None,
            )
        )

    # 2. Extract function calls.
    route_handler_names = {
        item["target"]
        for item in _extract_route_handlers(root_node, source)
    }

    for call in _extract_calls(root_node, source):
        if call["target"] in route_handler_names:
            continue

        edges.append(
            DependencyEdge(
                source_file=file_path,
                target=call["target"],
                relation_type="CALLS",
                line_number=call["line_number"],
                commit_sha=commit_sha,
            )
        )

    # 3. Extract Express route-to-handler relationships.
    for route in _extract_route_handlers(root_node, source):
        edges.append(
            DependencyEdge(
                source_file=file_path,
                target=route["target"],
                relation_type="ROUTE_HANDLER",
                line_number=route["line_number"],
                commit_sha=commit_sha,
            )
        )

    return edges