import json
import logging
import posixpath
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Literal

logger = logging.getLogger(__name__)

_SOURCE_EXTENSIONS = {".js", ".jsx", ".ts", ".tsx", ".vue"}
_RESOLVABLE_EXTENSIONS = (".js", ".jsx", ".ts", ".tsx", ".vue")
_INDEX_FOLDER_EXTENSIONS = set(_RESOLVABLE_EXTENSIONS)

_CRA_ENTRY_SCRIPTS = ("src/index.js", "src/index.tsx", "src/index.jsx")
_VITE_ENTRY_SCRIPTS = (
    "src/main.jsx",
    "src/main.js",
    "src/main.tsx",
    "src/main.ts",
    "src/index.jsx",
    "src/index.js",
    "src/index.tsx",
    "src/index.ts",
)

_VUE_SCRIPT_BLOCK_RE = re.compile(
    r"<script\b[^>]*>([\s\S]*?)</script>",
    re.IGNORECASE,
)
_IMPORT_FROM_RE = re.compile(
    r"(?:^|[;\n])\s*import(?!\s*\()\s+(?:[\w$*{}, \n\r\t]+?)\bfrom\s*(['\"])([^'\"\n]+)\1",
    re.MULTILINE,
)
_IMPORT_SIDE_EFFECT_RE = re.compile(
    r"(?:^|[;\n])\s*import\s*(['\"])([^'\"\n]+)\1",
    re.MULTILINE,
)
_EXPORT_FROM_RE = re.compile(
    r"(?:^|[;\n])\s*export\s+(?:type\s+)?(?:\*(?:\s+as\s+[\w$]+)?|\{[\w$, \n\r\t]*\})\s+from\s*(['\"])([^'\"\n]+)\1",
    re.MULTILINE,
)
_REQUIRE_RE = re.compile(r"\brequire\s*\(\s*(['\"])([^'\"\n]+)\1\s*\)")
_DYNAMIC_IMPORT_RE = re.compile(r"\bimport\s*\(\s*(['\"])([^'\"\n]+)\1\s*\)")

_HTML_SCRIPT_TAG_RE = re.compile(r"<script\b([^>]*)>", re.IGNORECASE)
_HTML_SRC_ATTR_RE = re.compile(r"""\bsrc\s*=\s*(['"])([^'"]+)\1""", re.IGNORECASE)

_REGEX_PRECEDERS = set("(=,:[!&|?{};\n")


@dataclass(frozen=True)
class FrontendValidationIssue:
    """Single deterministic validation error or warning for generated frontend code."""

    file_path: str
    message: str
    severity: Literal["error", "warning"] = "error"


@dataclass(frozen=True)
class FrontendValidationResult:
    """Structured result containing blocking errors and non-blocking warnings."""

    errors: list[FrontendValidationIssue]
    warnings: list[FrontendValidationIssue]

    @property
    def is_valid(self) -> bool:
        return not self.errors


def validate_safe_frontend_path(file_path: str) -> str:
    """Validate and normalize a relative POSIX frontend file path without stripping prefixes."""
    if not isinstance(file_path, str):
        raise ValueError("Every frontend file path must be a string.")

    if not file_path.strip() or file_path != file_path.strip():
        raise ValueError(f"Invalid frontend file path: {file_path}")

    if "\\" in file_path or ":" in file_path:
        raise ValueError(f"Invalid frontend file path: {file_path}")

    raw_parts = file_path.split("/")
    if any(part in ("", ".", "..") for part in raw_parts):
        raise ValueError(f"Invalid frontend file path: {file_path}")

    path = PurePosixPath(file_path)
    if (
        path.is_absolute()
        or ".." in path.parts
        or "." in path.parts
        or not path.parts
    ):
        raise ValueError(f"Invalid frontend file path: {file_path}")

    return path.as_posix()


def normalize_frontend_plan_path(file_path: str) -> str:
    """
    Validate a planned frontend path and strip any leading 'frontend/' prefix.
    Unsafe segments (including 'frontend/../x') are rejected before prefix stripping.
    """
    validated = validate_safe_frontend_path(file_path)
    parts = validated.split("/")
    while len(parts) > 1 and parts[0].lower() == "frontend":
        parts = parts[1:]
    return "/".join(parts)


def _prev_non_whitespace(code: str, idx: int) -> str:
    pos = idx - 1
    while pos >= 0 and code[pos] in " \t\r":
        pos -= 1
    return code[pos] if pos >= 0 else "\n"


def _consume_template_literal(code: str, start_idx: int) -> int:
    """
    Scan past a template literal starting at the opening backtick.
    Nested ${...} expressions are traversed so quotes/comments inside them stay balanced.
    """
    n = len(code)
    i = start_idx + 1
    while i < n:
        ch = code[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "`":
            return i + 1
        if ch == "$" and i + 1 < n and code[i + 1] == "{":
            i += 2
            brace_depth = 1
            while i < n and brace_depth > 0:
                inner = code[i]
                if inner == "\\":
                    i += 2
                    continue
                if inner in ("'", '"'):
                    quote = inner
                    i += 1
                    while i < n:
                        if code[i] == "\\":
                            i += 2
                            continue
                        if code[i] == quote:
                            i += 1
                            break
                        i += 1
                    continue
                if inner == "`":
                    i = _consume_template_literal(code, i)
                    continue
                if inner == "/" and i + 1 < n and code[i + 1] == "/":
                    while i < n and code[i] != "\n":
                        i += 1
                    continue
                if inner == "/" and i + 1 < n and code[i + 1] == "*":
                    end = code.find("*/", i + 2)
                    i = n if end == -1 else end + 2
                    continue
                if inner == "{":
                    brace_depth += 1
                elif inner == "}":
                    brace_depth -= 1
                i += 1
            continue
        i += 1
    return n


def _replace_span_with_spaces_preserving_newlines(
    out: list[str],
    segment: str,
) -> None:
    for ch in segment:
        out.append("\n" if ch == "\n" else " ")


def mask_js_comments_and_templates(code: str) -> str:
    """
    Mask // comments, /* */ comments, and template literal contents (`...`) with spaces
    while preserving exact string length, newlines, and quoted string literals ('...', "...").
    Because length and offsets are preserved 1-to-1, regex matches on the masked text
    yield exact character offsets in the original code.
    """
    out: list[str] = []
    n = len(code)
    i = 0

    while i < n:
        ch = code[i]

        if ch in ("'", '"'):
            quote = ch
            start = i
            i += 1
            while i < n:
                if code[i] == "\\":
                    i += 2
                    continue
                if code[i] == quote:
                    i += 1
                    break
                if code[i] == "\n":
                    break
                i += 1
            out.append(code[start:i])
            continue

        if ch == "`":
            end = _consume_template_literal(code, i)
            out.append("`")
            if end - i >= 2 and code[end - 1] == "`":
                _replace_span_with_spaces_preserving_newlines(out, code[i + 1 : end - 1])
                out.append("`")
            else:
                _replace_span_with_spaces_preserving_newlines(out, code[i + 1 : end])
            i = end
            continue

        if ch == "/" and i + 1 < n:
            nxt = code[i + 1]
            if nxt == "/":
                start = i
                i += 2
                while i < n and code[i] != "\n":
                    i += 1
                _replace_span_with_spaces_preserving_newlines(out, code[start:i])
                continue
            if nxt == "*":
                end = code.find("*/", i + 2)
                stop = n if end == -1 else end + 2
                _replace_span_with_spaces_preserving_newlines(out, code[i:stop])
                i = stop
                continue
            prev = _prev_non_whitespace(code, i)
            if prev in _REGEX_PRECEDERS:
                start = i
                i += 1
                in_class = False
                while i < n and code[i] != "\n":
                    if code[i] == "\\":
                        i += 2
                        continue
                    if code[i] == "[":
                        in_class = True
                    elif code[i] == "]":
                        in_class = False
                    elif code[i] == "/" and not in_class:
                        i += 1
                        break
                    i += 1
                out.append(code[start:i])
                continue

        out.append(ch)
        i += 1

    return "".join(out)


def strip_js_comments_and_templates(code: str) -> str:
    """Backward-compatible wrapper returning comment/template-masked JS code."""
    return mask_js_comments_and_templates(code)


def _iter_code_import_matches(
    file_path: str,
    content: str,
) -> list[tuple[str, int, int]]:
    """
    Find all static import/export/require/import() specifiers and their exact
    character spans (start, end) inside the original file content.
    """
    suffix = PurePosixPath(file_path).suffix.lower()
    if suffix not in _SOURCE_EXTENSIONS:
        return []

    if suffix == ".vue":
        regions = [
            (match.start(1), match.group(1))
            for match in _VUE_SCRIPT_BLOCK_RE.finditer(content)
        ]
        if not regions:
            return []
    else:
        regions = [(0, content)]

    matches: list[tuple[str, int, int]] = []
    seen_spans: set[tuple[int, int]] = set()

    for base_offset, source_text in regions:
        masked = mask_js_comments_and_templates(source_text)
        for pattern in (
            _IMPORT_FROM_RE,
            _IMPORT_SIDE_EFFECT_RE,
            _EXPORT_FROM_RE,
            _REQUIRE_RE,
            _DYNAMIC_IMPORT_RE,
        ):
            for match in pattern.finditer(masked):
                spec = match.group(2).strip()
                span = (base_offset + match.start(2), base_offset + match.end(2))
                if spec and span not in seen_spans:
                    seen_spans.add(span)
                    matches.append((spec, span[0], span[1]))

    return matches


def extract_import_specifiers(file_path: str, content: str) -> list[str]:
    """Extract static import/export/require/import() specifiers from JS/TS/Vue code."""
    ordered: list[str] = []
    seen: set[str] = set()
    for spec, _, _ in _iter_code_import_matches(file_path, content):
        if spec not in seen:
            seen.add(spec)
            ordered.append(spec)
    return ordered


def _is_relative_specifier(specifier: str) -> bool:
    return (
        specifier in (".", "..")
        or specifier.startswith("./")
        or specifier.startswith("../")
    )


def _is_alias_specifier(specifier: str) -> bool:
    return specifier.startswith("@/") or specifier.startswith("~/")


def _extract_tsconfig_aliases(generated_files: dict[str, str]) -> dict[str, str]:
    """Extract simple '@/*' -> 'src/*' style aliases from tsconfig/jsconfig if valid."""
    aliases: dict[str, str] = {}
    for cfg_name in ("tsconfig.json", "tsconfig.app.json", "jsconfig.json"):
        raw = generated_files.get(cfg_name)
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        compiler_opts = data.get("compilerOptions")
        if not isinstance(compiler_opts, dict):
            continue
        paths = compiler_opts.get("paths")
        if not isinstance(paths, dict):
            continue
        for key, targets in paths.items():
            if (
                isinstance(key, str)
                and key.endswith("/*")
                and isinstance(targets, list)
                and targets
                and isinstance(targets[0], str)
            ):
                alias_prefix = key[:-1]
                target_prefix = targets[0].removesuffix("*").lstrip("./")
                aliases[alias_prefix] = target_prefix
    return aliases


def _resolve_candidate_paths(
    base_target: str,
    file_set: set[str],
    lower_file_map: dict[str, str],
) -> tuple[str | None, str | None]:
    """
    Resolve a normalized POSIX target against generated files.
    Returns (exact_match, case_mismatch_real_path).
    """
    candidates = [base_target]
    candidates.extend(f"{base_target}{ext}" for ext in _RESOLVABLE_EXTENSIONS)
    candidates.extend(f"{base_target}/index{ext}" for ext in _RESOLVABLE_EXTENSIONS)

    for candidate in candidates:
        if candidate in file_set:
            return candidate, None

    for candidate in candidates:
        matched = lower_file_map.get(candidate.lower())
        if matched is not None:
            return None, matched

    return None, None


def validate_relative_imports(
    generated_files: dict[str, str],
) -> tuple[list[FrontendValidationIssue], list[FrontendValidationIssue]]:
    """Validate relative imports (errors) and alias imports (warnings)."""
    errors: list[FrontendValidationIssue] = []
    warnings: list[FrontendValidationIssue] = []
    file_set = set(generated_files.keys())
    lower_file_map = {path.lower(): path for path in generated_files}
    aliases = _extract_tsconfig_aliases(generated_files)

    for file_path, content in generated_files.items():
        if PurePosixPath(file_path).suffix.lower() not in _SOURCE_EXTENSIONS:
            continue

        specifiers = extract_import_specifiers(file_path, content)
        source_dir = PurePosixPath(file_path).parent

        for spec in specifiers:
            clean_spec = spec.split("?", 1)[0].split("#", 1)[0]

            if _is_relative_specifier(clean_spec):
                parts = list(source_dir.parts)
                escaped = False
                for segment in clean_spec.split("/"):
                    if segment in ("", "."):
                        continue
                    if segment == "..":
                        if not parts:
                            escaped = True
                            break
                        parts.pop()
                    else:
                        parts.append(segment)

                if escaped:
                    errors.append(
                        FrontendValidationIssue(
                            file_path=file_path,
                            message=(
                                f"Relative import '{spec}' in '{file_path}' "
                                "escapes the frontend project root via '..'."
                            ),
                            severity="error",
                        )
                    )
                    continue

                if not parts:
                    errors.append(
                        FrontendValidationIssue(
                            file_path=file_path,
                            message=(
                                f"Relative import '{spec}' in '{file_path}' "
                                "resolves to the project root instead of a file."
                            ),
                            severity="error",
                        )
                    )
                    continue

                target = "/".join(parts)
                exact_match, case_mismatch = _resolve_candidate_paths(
                    target, file_set, lower_file_map
                )
                if exact_match is not None:
                    continue

                if case_mismatch is not None:
                    errors.append(
                        FrontendValidationIssue(
                            file_path=file_path,
                            message=(
                                f"Relative import '{spec}' in '{file_path}' resolves to "
                                f"'{target}', which differs in casing from existing file "
                                f"'{case_mismatch}'."
                            ),
                            severity="error",
                        )
                    )
                else:
                    errors.append(
                        FrontendValidationIssue(
                            file_path=file_path,
                            message=(
                                f"Unresolved relative import '{spec}' in '{file_path}' "
                                f"(resolved to '{target}', not found in generated files)."
                            ),
                            severity="error",
                        )
                    )
                continue

            if _is_alias_specifier(clean_spec):
                alias_resolved = False
                for alias_prefix, target_prefix in aliases.items():
                    if clean_spec.startswith(alias_prefix):
                        mapped = (
                            f"{target_prefix.rstrip('/')}/{clean_spec[len(alias_prefix):]}"
                            if target_prefix
                            else clean_spec[len(alias_prefix):]
                        )
                        exact_match, _ = _resolve_candidate_paths(
                            mapped, file_set, lower_file_map
                        )
                        if exact_match is not None:
                            alias_resolved = True
                            break
                if not alias_resolved:
                    warnings.append(
                        FrontendValidationIssue(
                            file_path=file_path,
                            message=(
                                f"Alias import '{spec}' in '{file_path}' could not be "
                                "statically resolved."
                            ),
                            severity="warning",
                        )
                    )

    return errors, warnings


def _candidate_lookup_name(candidate_path: str) -> str:
    """
    Determine the logical module name of a generated file:
    - For script/SFC index files (.js/.jsx/.ts/.tsx/.vue), use parent folder name.
    - For all other files (including index.css, index.json), use file stem.
    """
    path = PurePosixPath(candidate_path)
    ext = path.suffix.lower()
    if (
        path.stem.lower() == "index"
        and ext in _INDEX_FOLDER_EXTENSIONS
        and path.parent != PurePosixPath(".")
    ):
        return path.parent.name
    return path.stem


def _requested_name_and_ext(clean_spec: str) -> tuple[str | None, str]:
    """Extract target lookup name and explicit extension (if any) from a relative spec."""
    sp = PurePosixPath(clean_spec)
    if sp.name in ("", ".", ".."):
        return None, ""

    spec_ext = sp.suffix.lower()
    spec_stem = sp.stem

    if spec_stem.lower() == "index" and (
        spec_ext == "" or spec_ext in _INDEX_FOLDER_EXTENSIONS
    ):
        parent_name = sp.parent.name
        if parent_name not in ("", ".", ".."):
            return parent_name, spec_ext
        return None, spec_ext

    return spec_stem, spec_ext


def _is_compatible_extension(candidate_path: str, spec_ext: str) -> bool:
    cand_ext = PurePosixPath(candidate_path).suffix.lower()
    if not spec_ext:
        return cand_ext in _RESOLVABLE_EXTENSIONS
    return cand_ext == spec_ext


def _compute_rewritten_relative_specifier(
    source_file: str,
    target_file: str,
    *,
    spec_ext: str,
    query_suffix: str,
) -> str:
    source_dir = PurePosixPath(source_file).parent.as_posix()
    target_p = PurePosixPath(target_file)
    target_ext = target_p.suffix.lower()

    if spec_ext:
        rel_target = target_file
    elif (
        target_p.stem.lower() == "index"
        and target_ext in _INDEX_FOLDER_EXTENSIONS
        and target_p.parent != PurePosixPath(".")
    ):
        rel_target = target_p.parent.as_posix()
    else:
        rel_target = target_p.with_suffix("").as_posix()

    rel = posixpath.relpath(rel_target, start=source_dir)
    if not rel.startswith("./") and not rel.startswith("../"):
        rel = f"./{rel}"

    return f"{rel}{query_suffix}"


def _resolves_relative_specifier(
    source_file: str,
    clean_spec: str,
    file_set: set[str],
    lower_file_map: dict[str, str],
) -> bool:
    source_dir = PurePosixPath(source_file).parent
    parts = list(source_dir.parts)
    for segment in clean_spec.split("/"):
        if segment in ("", "."):
            continue
        if segment == "..":
            if not parts:
                return False
            parts.pop()
        else:
            parts.append(segment)

    if not parts:
        return False

    target = "/".join(parts)
    exact_match, _ = _resolve_candidate_paths(target, file_set, lower_file_map)
    return exact_match is not None


def fix_unambiguous_relative_imports(
    generated_files: dict[str, str],
) -> tuple[dict[str, str], list[str]]:
    """
    Deterministically fix broken relative imports when exactly one generated file
    with a compatible type matches the target name (or parent folder name for
    script/SFC index.* files).

    Does NOT rewrite when:
    - the existing relative import already resolves,
    - 0 or >=2 compatible files match (ambiguous),
    - the single match is the source file itself (self-import),
    - the file type/extension differs (e.g. .css never matches .js).

    Replaces only exact import specifier spans inside code and returns
    (updated_files, rewrite_descriptions).
    """
    if not generated_files:
        return dict(generated_files), []

    updated = dict(generated_files)
    rewrites: list[str] = []
    file_set = set(generated_files.keys())
    lower_file_map = {path.lower(): path for path in generated_files}

    candidates_by_name: dict[str, list[str]] = {}
    for candidate_path in generated_files:
        name_key = _candidate_lookup_name(candidate_path).lower()
        candidates_by_name.setdefault(name_key, []).append(candidate_path)

    for file_path, content in generated_files.items():
        if PurePosixPath(file_path).suffix.lower() not in _SOURCE_EXTENSIONS:
            continue

        span_edits: list[tuple[int, int, str]] = []
        for spec, start, end in _iter_code_import_matches(file_path, content):
            if "?" in spec or "#" in spec:
                split_idx = min(
                    idx for idx in (spec.find("?"), spec.find("#")) if idx != -1
                )
                clean_spec = spec[:split_idx]
                query_suffix = spec[split_idx:]
            else:
                clean_spec = spec
                query_suffix = ""

            if not _is_relative_specifier(clean_spec):
                continue

            if _resolves_relative_specifier(
                file_path, clean_spec, file_set, lower_file_map
            ):
                continue

            requested_name, spec_ext = _requested_name_and_ext(clean_spec)
            if not requested_name:
                continue

            matching = [
                cand
                for cand in candidates_by_name.get(requested_name.lower(), ())
                if _is_compatible_extension(cand, spec_ext)
            ]
            if len(matching) != 1:
                continue

            target_file = matching[0]
            if target_file == file_path:
                continue

            new_spec = _compute_rewritten_relative_specifier(
                file_path,
                target_file,
                spec_ext=spec_ext,
                query_suffix=query_suffix,
            )
            if new_spec == spec:
                continue

            raw_literal = content[start:end]
            leading_ws = len(raw_literal) - len(raw_literal.lstrip())
            trailing_ws = len(raw_literal) - len(raw_literal.rstrip())
            adj_start = start + leading_ws
            adj_end = end - trailing_ws

            span_edits.append((adj_start, adj_end, new_spec))
            desc = (
                f"{file_path}: rewrote '{spec}' -> '{new_spec}' "
                f"(target '{target_file}')"
            )
            rewrites.append(desc)
            logger.info("Deterministic import rewrite: %s", desc)

        if span_edits:
            new_content = content
            for adj_start, adj_end, replacement in sorted(
                span_edits, key=lambda item: item[0], reverse=True
            ):
                new_content = (
                    new_content[:adj_start] + replacement + new_content[adj_end:]
                )
            updated[file_path] = new_content

    return updated, rewrites


def _extract_html_local_scripts(html_content: str) -> list[str]:
    scripts: list[str] = []
    for tag_match in _HTML_SCRIPT_TAG_RE.finditer(html_content):
        attrs = tag_match.group(1)
        src_match = _HTML_SRC_ATTR_RE.search(attrs)
        if not src_match:
            continue
        src = src_match.group(2).strip()
        if src.startswith(("http://", "https://", "//", "%PUBLIC_URL%")):
            continue
        scripts.append(src)
    return scripts


def _detect_build_tools(package_data: dict) -> tuple[bool, bool, bool]:
    deps: set[str] = set()
    for section in ("dependencies", "devDependencies"):
        block = package_data.get(section)
        if isinstance(block, dict):
            deps.update(str(k).lower() for k in block.keys())

    scripts = package_data.get("scripts")
    script_values = (
        " ".join(str(v).lower() for v in scripts.values())
        if isinstance(scripts, dict)
        else ""
    )

    has_vite = "vite" in deps or bool(re.search(r"\bvite\b", script_values))
    has_cra = "react-scripts" in deps or "react-scripts" in script_values
    has_angular_cli = (
        "@angular/cli" in deps
        or "@angular-devkit/build-angular" in deps
        or bool(re.search(r"\bng\b", script_values))
    )
    return has_vite, has_cra, has_angular_cli


def validate_package_entry_coherence(
    generated_files: dict[str, str],
    frontend_framework: str,
) -> tuple[list[FrontendValidationIssue], list[FrontendValidationIssue]]:
    """Validate minimal coherence between package.json and generated entry files."""
    errors: list[FrontendValidationIssue] = []
    warnings: list[FrontendValidationIssue] = []

    raw_pkg = generated_files.get("package.json")
    if raw_pkg is None:
        errors.append(
            FrontendValidationIssue(
                file_path="package.json",
                message="Missing 'package.json' in generated frontend files.",
                severity="error",
            )
        )
        return errors, warnings

    try:
        pkg_data = json.loads(raw_pkg)
    except json.JSONDecodeError as exc:
        errors.append(
            FrontendValidationIssue(
                file_path="package.json",
                message=f"'package.json' is not valid JSON: {exc}",
                severity="error",
            )
        )
        return errors, warnings

    if not isinstance(pkg_data, dict) or not pkg_data:
        errors.append(
            FrontendValidationIssue(
                file_path="package.json",
                message="'package.json' must be a non-empty JSON object.",
                severity="error",
            )
        )
        return errors, warnings

    framework = (frontend_framework or "").strip().lower()
    has_vite, has_cra, has_angular_cli = _detect_build_tools(pkg_data)
    file_set = set(generated_files.keys())

    if has_vite and has_cra:
        errors.append(
            FrontendValidationIssue(
                file_path="package.json",
                message=(
                    "Conflicting build tools in 'package.json': both 'vite' and "
                    "'react-scripts' are declared."
                ),
                severity="error",
            )
        )
        return errors, warnings

    # Angular: minimal checks only.
    if framework == "angular" or (has_angular_cli and not has_vite and not has_cra):
        has_html = "src/index.html" in file_set or "index.html" in file_set
        if not has_html:
            errors.append(
                FrontendValidationIssue(
                    file_path="package.json",
                    message="Angular project is missing 'src/index.html' (or 'index.html').",
                    severity="error",
                )
            )
        if "src/main.ts" not in file_set:
            errors.append(
                FrontendValidationIssue(
                    file_path="package.json",
                    message="Angular project is missing 'src/main.ts'.",
                    severity="error",
                )
            )
        if not has_angular_cli:
            warnings.append(
                FrontendValidationIssue(
                    file_path="package.json",
                    message="Angular CLI tool was not detected in 'package.json'.",
                    severity="warning",
                )
            )
        return errors, warnings

    if has_cra:
        has_cra_html = "public/index.html" in file_set
        has_cra_script = any(path in file_set for path in _CRA_ENTRY_SCRIPTS)
        if not has_cra_html or not has_cra_script:
            has_vite_layout = "index.html" in file_set or any(
                path in file_set for path in ("src/main.jsx", "src/main.js", "src/main.tsx", "src/main.ts")
            )
            if has_vite_layout:
                errors.append(
                    FrontendValidationIssue(
                        file_path="package.json",
                        message=(
                            "'package.json' uses 'react-scripts' (Create React App), which is "
                            "inconsistent with the Vite entry files present (index.html / src/main.*); "
                            "replace 'react-scripts' with Vite ('vite' and '@vitejs/plugin-react')."
                        ),
                        severity="error",
                    )
                )
            else:
                missing_parts = []
                if not has_cra_html:
                    missing_parts.append("public/index.html")
                if not has_cra_script:
                    missing_parts.append("src/index.js")
                errors.append(
                    FrontendValidationIssue(
                        file_path="package.json",
                        message=(
                            "'package.json' uses 'react-scripts' (Create React App), which "
                            f"requires {', '.join(missing_parts)}."
                        ),
                        severity="error",
                    )
                )
        return errors, warnings

    if has_vite:
        if "index.html" not in file_set:
            errors.append(
                FrontendValidationIssue(
                    file_path="package.json",
                    message="Vite project requires 'index.html' at the frontend root.",
                    severity="error",
                )
            )
            return errors, warnings

        html_content = generated_files["index.html"]
        local_scripts = _extract_html_local_scripts(html_content)
        if local_scripts:
            for raw_src in local_scripts:
                clean_src = raw_src.split("?", 1)[0].split("#", 1)[0]
                if clean_src.startswith("/"):
                    clean_src = clean_src.lstrip("/")
                elif clean_src.startswith("./"):
                    clean_src = clean_src[2:]

                if ".." in clean_src.split("/") or clean_src not in file_set:
                    errors.append(
                        FrontendValidationIssue(
                            file_path="index.html",
                            message=(
                                f"Vite 'index.html' references script '{raw_src}', "
                                f"but '{clean_src}' does not exist in generated files."
                            ),
                            severity="error",
                        )
                    )
        else:
            has_entry_script = any(path in file_set for path in _VITE_ENTRY_SCRIPTS)
            if not has_entry_script:
                errors.append(
                    FrontendValidationIssue(
                        file_path="index.html",
                        message=(
                            "Vite project has no <script src='...'> in 'index.html' "
                            "and no entry script (e.g. src/main.jsx) in generated files."
                        ),
                        severity="error",
                    )
                )
            else:
                warnings.append(
                    FrontendValidationIssue(
                        file_path="index.html",
                        message="Vite 'index.html' does not explicitly declare a local <script src='...'> tag.",
                        severity="warning",
                    )
                )
        return errors, warnings

    # Ambiguous / unrecognized build tool: warn only, do not block unless HTML entry is missing.
    warnings.append(
        FrontendValidationIssue(
            file_path="package.json",
            message=(
                "Could not identify a standard build tool (vite, react-scripts, or @angular/cli) "
                "in 'package.json'; skipping bundler-specific checks."
            ),
            severity="warning",
        )
    )
    if "index.html" not in file_set and "public/index.html" not in file_set:
        errors.append(
            FrontendValidationIssue(
                file_path="package.json",
                message="Frontend project is missing an HTML entry file ('index.html').",
                severity="error",
            )
        )

    return errors, warnings


def validate_frontend_project(
    generated_files: dict[str, str],
    frontend_framework: str,
) -> FrontendValidationResult:
    """
    Run deterministic validation checks on the generated frontend files (zero LLM calls).
    Returns blocking errors and non-blocking warnings.
    """
    errors: list[FrontendValidationIssue] = []
    warnings: list[FrontendValidationIssue] = []

    if not isinstance(generated_files, dict) or not generated_files:
        errors.append(
            FrontendValidationIssue(
                file_path="package.json",
                message="Generated frontend files dictionary is empty.",
                severity="error",
            )
        )
        return FrontendValidationResult(errors=errors, warnings=warnings)

    for file_path in generated_files:
        try:
            validated = validate_safe_frontend_path(file_path)
        except ValueError as exc:
            errors.append(
                FrontendValidationIssue(
                    file_path=str(file_path),
                    message=str(exc),
                    severity="error",
                )
            )
            continue

        if validated.split("/")[0].lower() == "frontend":
            errors.append(
                FrontendValidationIssue(
                    file_path=file_path,
                    message=(
                        f"Path '{file_path}' must be relative to the frontend root "
                        "without a 'frontend/' prefix."
                    ),
                    severity="error",
                )
            )

    import_errors, import_warnings = validate_relative_imports(generated_files)
    errors.extend(import_errors)
    warnings.extend(import_warnings)

    pkg_errors, pkg_warnings = validate_package_entry_coherence(
        generated_files, frontend_framework
    )
    errors.extend(pkg_errors)
    warnings.extend(pkg_warnings)

    return FrontendValidationResult(errors=errors, warnings=warnings)
