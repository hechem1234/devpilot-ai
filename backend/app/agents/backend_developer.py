
import json
from pathlib import PurePosixPath
import ast
from app.llm.ollama_client import ollama_client


def parse_backend_file_plan(response: str) -> list[str]:
    """Parse and validate the backend file generation plan."""

    try:
        data = json.loads(response)
    except json.JSONDecodeError as exc:
        raise ValueError("Backend file plan is not valid JSON.") from exc

    if not isinstance(data, dict):
        raise ValueError("Backend file plan must be a JSON object.")

    files = data.get("files")

    if not isinstance(files, list) or not files:
        raise ValueError("Backend file plan must contain a non-empty files list.")

    if len(files) > 15:
        raise ValueError("Backend file plan exceeds the maximum of 15 files.")

    validated_files = []
    seen = set()

    for file_path in files:
        if not isinstance(file_path, str) or not file_path.strip():
            raise ValueError("Every planned file path must be a non-empty string.")

        path = PurePosixPath(file_path)

        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Invalid backend file path: {file_path}")

        if file_path in seen:
            raise ValueError(f"Duplicate backend file path: {file_path}")

        seen.add(file_path)
        validated_files.append(file_path)

    return validated_files


async def plan_backend_files(
    requirements: str,
    architecture: dict,
    backend_framework: str,
) -> list[str]:
    """Ask the LLM to plan the backend files without generating their content."""


    prompt = f"""
You are a senior backend software architect.

Your task is to plan ALL necessary files for a complete backend application.

REQUIREMENTS:
{requirements}

APPROVED ARCHITECTURE:
{json.dumps(architecture, indent=2)}

FRAMEWORK:
{backend_framework}

MANDATORY FILES:
1. app/main.py
2. app/database.py
3. At least one SQLAlchemy model file inside app/models/
4. At least one Pydantic schema file inside app/schemas/
5. At least one API router file inside app/routers/
7. CRUD LAYER:
   - If the application uses database operations, include CRUD files.
   - Place them inside app/crud/.
   - Use filenames derived from the actual domain entities.
   - CRUD files must contain database access operations.

8. SERVICE LAYER:
   - If the application contains business logic, include service files.
   - Place them inside app/services/.
   - Use meaningful filenames derived from the business domain.
   - Services must use CRUD functions when database operations are required.

9. ROUTER LAYER:
   - Routers must call services instead of directly implementing business logic.
   - Routers must not directly execute SQLAlchemy queries.
RULES:
1. Follow the explicit requirements.
2. Follow the approved architecture.
3. Do not invent features.
4. Do not add authentication, users, roles or permissions unless explicitly required.
5. Use clear separation of concerns.
6. Include all mandatory files.
7. Use relative paths.
8. Maximum 15 files.
9. Do not generate source code.
10. Every file must have a clear responsibility.

Return ONLY valid JSON in this exact structure:
{{
    "files": [
        "app/main.py",
        "app/database.py",
        "app/models/<domain_model>.py",
        "app/schemas/<domain_schema>.py",
        "app/routers/<domain_router>.py"
    ]
}}
"""


    response = await ollama_client.generate(
        prompt,
        format="json",
        num_predict=512
    )

    return parse_backend_file_plan(response)


def get_file_responsibility(file_path: str) -> str:
    """Return strict responsibilities and architectural constraints."""

    path = PurePosixPath(file_path)
    name = path.name

    if name == "database.py":
        return """
FILE RESPONSIBILITY: DATABASE CONFIGURATION ONLY.

This file is the single source of truth for database configuration.

MUST contain:
- DATABASE_URL.
- SQLAlchemy declarative Base.
- SQLAlchemy engine.
- SessionLocal.
- get_db() dependency.

MUST NOT contain:
- Any application ORM model.
- Any Pydantic schema.
- Any FastAPI application.
- Any API endpoint or router.
- Any business logic.

IMPORTANT:
- Define Base exactly once.
- Use SQLite with check_same_thread=False when appropriate.
- Export Base, engine, SessionLocal and get_db.
"""

    if "models" in path.parts:
        return """
FILE RESPONSIBILITY: SQLALCHEMY ORM MODELS ONLY.

MUST:
- Import Base from app.database.
- Define SQLAlchemy ORM model classes.
- Use appropriate SQLAlchemy Column types.
- Use datetime for date and time fields.
- Use datetime.utcnow as the default for creation_date when required.

STRICT RULES:
- NEVER call declarative_base().
- NEVER define Base.
- NEVER create an engine or SessionLocal.
- NEVER define get_db().
- NEVER define Pydantic schemas.
- NEVER define FastAPI routes or applications.
- NEVER redefine database configuration.
- Define only models belonging to this module.

The database Base must always come from app.database.
"""


    if "schemas" in path.parts:
        return """
FILE RESPONSIBILITY: PYDANTIC SCHEMAS ONLY.

MUST:
- Define request and response schemas required by the application.
- Use Pydantic BaseModel.
- Derive schema names from the actual domain models,
  requirements and approved architecture.
- Use meaningful names that reflect the application's domain.
- Define creation, update and response schemas when required.
- Use types consistent with the corresponding SQLAlchemy models.
- Use Optional fields or appropriate default values for
  partial update schemas when partial updates are required.
- Configure ORM serialization using ConfigDict(from_attributes=True)
  when using Pydantic v2 and ORM object serialization is needed.

MUST NOT:
- Define SQLAlchemy ORM models.
- Import or create SQLAlchemy Base.
- Create database engines or sessions.
- Define FastAPI applications or endpoints.
- Duplicate database configuration.
- Invent schemas or fields unrelated to the requirements.

IMPORTANT:
- Do not use fixed entity names such as Task, Product or User.
- Do not assume the application is a task management system.
- Derive all schema names and fields from the actual application domain.
- Do not use SQLAlchemy Column in schemas.
- Do not use ORM classes as Pydantic schemas.
- Keep field types consistent with the corresponding ORM models.
"""



    if "routers" in PurePosixPath(file_path).parts or "routes" in PurePosixPath(file_path).parts:
        return """
API ROUTES ONLY.

ROUTER LAYER RESPONSIBILITY:

This file defines HTTP API endpoints.

RULES:
- Create an APIRouter.
- Import Pydantic schemas directly from their modules.
- Import the required Pydantic schemas from their actual generated modules.
- Import the required service functions from their actual generated modules.
- Derive module paths, class names and function names from the generated files.
- Never assume fixed domain-specific module or class names.
- Never assume that app.schemas or app.services automatically
  exports classes or functions defined in submodules.
  - Use the actual module paths and function names from previously
  generated files.
- Call service functions to execute application use cases.
- Use Depends(get_db) for database session dependencies.
- Pass the database session to services when needed.
- Use HTTPException for appropriate HTTP errors.
- Define only HTTP request and response handling.
- Never execute SQLAlchemy queries directly.
- Never import or call CRUD functions directly.
- Never implement business logic.
- Never create database engines or sessions.
- Never redefine models or schemas.
"""

    if name == "main.py":
        return """
FILE RESPONSIBILITY: FASTAPI APPLICATION ENTRY POINT ONLY.

MUST:
- Create exactly one FastAPI application.
- Import and register existing API routers.
- Create database tables using Base.metadata.create_all
  when appropriate.
- Import Base and engine from app.database if required.

MUST NOT:
- Define SQLAlchemy Base.
- Call declarative_base().
- Define SQLAlchemy ORM models.
- Define Pydantic schemas.
- Create SessionLocal or another database engine.
- Redefine get_db().
- Implement CRUD endpoints directly.
- Duplicate code from routers, models or schemas.

IMPORTANT:
main.py must assemble existing components, not reimplement them.
"""

    if name == "requirements.txt":
        return """
FILE RESPONSIBILITY: PYTHON DEPENDENCIES ONLY.

MUST include the dependencies required by the selected architecture,
such as:
- fastapi
- uvicorn
- sqlalchemy
- pydantic

MUST NOT contain Python code or explanations.
"""


    if "crud" in PurePosixPath(file_path).parts:
        return """
CRUD LAYER RESPONSIBILITY:

This file contains database access operations.

RULES:
- Import SQLAlchemy models directly from their actual generated modules.
- Derive model names and module paths from previously generated files.
- Use the actual model module paths from previously generated files.
- Never assume app.models automatically exports model classes.
- Use SQLAlchemy Session from sqlalchemy.orm.
- Implement database operations such as create, get, list, update and delete.
- Receive the database session as an argument.
- Never create a database engine or session.
- Never define FastAPI routes.
- Never define business logic.
- Never redefine ORM models or Pydantic schemas.
- Return ORM objects or None when appropriate.
"""


    if "services" in PurePosixPath(file_path).parts:
        return """
SERVICE LAYER RESPONSIBILITY:

This file contains application business logic.

RULES:
- Import CRUD functions directly from their actual generated modules.
- Derive function names and module paths from previously generated files.
- Use the actual CRUD module paths and function names from
  previously generated files.
- Never assume app.crud automatically exports CRUD functions.
- Coordinate CRUD operations to implement business use cases.
- Apply business rules and validate business conditions.
- Receive the database session as a function argument.
- Return results or raise appropriate application-level errors.
- Never define FastAPI routes or APIRouter instances.
- Never execute SQLAlchemy queries directly.
- Never create database engines or sessions.
- Never redefine SQLAlchemy models or Pydantic schemas.
- Keep business logic independent from HTTP request handling.
"""

    return """

Follow the single responsibility principle.

Generate only the components belonging to this file.
Import shared components from their designated modules.
Never redefine components already owned by another module.
Do not duplicate database configuration, ORM models,
Pydantic schemas or API endpoints.
"""


async def generate_backend_file(
    file_path: str,
    requirements: str,
    architecture: dict,
    backend_framework: str,
    generated_files: dict[str, str] | None = None,
) -> str:
    """Generate the complete source code of one backend file."""
    responsibility = get_file_responsibility(file_path)

    file_specific_rules = ""

    if "schemas" in PurePosixPath(file_path).parts:
        file_specific_rules = """
SCHEMA FILE - MANDATORY RULES:

- Use Pydantic only.
- Import BaseModel and Field from pydantic when needed.
- NEVER import FastAPI.
- NEVER import SQLAlchemy.
- NEVER import ORM models.
- NEVER define SQLAlchemy columns or ORM classes.
- Define request and response schemas only.
- Derive schema names and fields from the actual application
  requirements, approved architecture and generated ORM models.
- Define creation, update and response schemas when required.
- Use appropriate types consistent with the corresponding ORM models.
- Use Optional fields or suitable defaults for partial updates.
- Use ConfigDict(from_attributes=True) when ORM serialization is needed.
- Do not define API endpoints or database operations.
- Never assume the application is a task management system.
- Do not use fixed entity names such as Task, Product or User.
"""

    elif PurePosixPath(file_path).name == "main.py":
        file_specific_rules = """
MAIN.PY - MANDATORY RULES:

- This file is ONLY the FastAPI application entry point.
- Import FastAPI from fastapi.
- Import the routers defined in the approved architecture
  and generated backend files.
- Use the actual module paths and router variable names.
- Do not assume a tasks router or any fixed application domain.
- Create the FastAPI application instance.
- Register the existing router using app.include_router().
- Reuse components from previously generated files.

STRICTLY FORBIDDEN:
- Do not define SQLAlchemy models.
- Do not define Pydantic schemas or BaseModel classes.
- Do not define database Base.
- Do not create a database engine.
- Do not define SessionLocal or DATABASE_URL.
- Do not define API endpoints in this file.
- Do not duplicate code from database.py, models or schemas.

The file must only initialize the FastAPI application
and register existing routers.
"""


    generated_files = generated_files or {}

    previous_files_context = ""

    if generated_files:
        previous_files_context = "\n\n".join(
            f"""
========== EXISTING FILE: {path} ==========

{code}

========== END OF FILE ==========
"""
            for path, code in generated_files.items()
        )
    else:
        previous_files_context = "No files have been generated yet."

    prompt = f"""
You are a senior Python backend engineer.

Generate ONE complete, executable Python source file.

FILE PATH:
{file_path}

REQUIREMENTS:
{requirements}
FILE RESPONSIBILITY:
{responsibility}

FILE-SPECIFIC RULES:
{file_specific_rules}
APPROVED ARCHITECTURE:
{json.dumps(architecture, indent=2)}
PREVIOUSLY GENERATED FILES:
{previous_files_context}

IMPORTANT CROSS-FILE RULES:

1. The previous files already exist in the project.
2. Reuse their classes, functions and variables through imports.
3. Never redefine a class or function already defined in another file.
4. Keep imports consistent with the actual previous file contents.
5. If you need a component, import it from its existing module.
6. Do not modify or regenerate previous files.
7. Ensure that the generated file integrates with the existing files.

FRAMEWORK:
{backend_framework}

STRICT RULES:

1. Generate code ONLY for the requested file.
2. Respect the responsibility of the file based on its path.
3. Never put unrelated components in the same file.
4. Import EVERY class, function and variable used in the code.
5. Never use undefined names.
6. Use synchronous SQLAlchemy sessions consistently:
   - db.commit(), not await db.commit()
   - db.delete(), not await db.delete()
7. Use SQLAlchemy ORM models only in model files.
8. Use Pydantic schemas for API request and response validation.
9. Keep API routes in router files, not database.py or model files.
10. Keep database.py limited to:
    - DATABASE_URL
    - SQLAlchemy engine
    - SessionLocal
    - Base
    - get_db dependency, if needed
11. Do not duplicate models or database configuration.
12. Do not invent features.
13. Do not add authentication, users or roles unless explicitly required.
14. Include all necessary imports.
15. Do not use placeholders, TODO comments or incomplete functions.
16. Do not generate other files.
17. Maintain the architecture dependency direction:
    Router -> Service -> CRUD -> Model -> Database.

18. Routers must import services, never CRUD modules directly.

19. Services must import CRUD modules, never implement SQL queries directly.

20. CRUD modules must access SQLAlchemy models and perform database operations.

21. Each layer must reuse components from previously generated files.
    Never duplicate functionality from another layer.
QUALITY CHECK BEFORE ANSWERING:

- Check every identifier used in the file.
- Check that every required import exists.
- Check that the file has one clear responsibility.
- Check that the code is consistent with the approved architecture.

Return ONLY the complete source code.
No Markdown fences.
No explanations.
"""




    max_retries = 2

    response = await ollama_client.generate(
        prompt,
        num_predict=2048
    )

    content = response.strip()

    for attempt in range(max_retries + 1):
        try:
            # Remove Markdown code fences if present.
            if content.startswith("```"):
                first_newline = content.find("\n")
                closing_fence = content.find("\n```", first_newline + 1)

                if first_newline == -1 or closing_fence == -1:
                    raise ValueError("Malformed Markdown code fence.")

                content = content[first_newline + 1:closing_fence].strip()

            if not content:
                raise ValueError(f"Generated file is empty: {file_path}")

            # Check Python syntax.
            ast.parse(content)

            # Check file responsibility.
            validate_backend_file(file_path, content)

            print(f"File validated successfully: {file_path}")
            return content

        except (SyntaxError, ValueError) as exc:
            print(
                f"Validation failed for {file_path} "
                f"(attempt {attempt + 1}/{max_retries + 1}): {exc}"
            )

            if attempt == max_retries:
                raise ValueError(
                    f"Could not generate a valid file: {file_path}"
                ) from exc

            content = await repair_backend_file(
                file_path=file_path,
                content=content,
                error=str(exc),
                requirements=requirements,
                architecture=architecture,
                backend_framework=backend_framework,
                generated_files=generated_files,
            )

    raise RuntimeError(f"Unexpected generation failure: {file_path}")




def validate_backend_file(file_path: str, content: str) -> None:
    """Validate syntax, imports and architectural responsibilities."""


    path = PurePosixPath(file_path)
    tree = ast.parse(content)

    # --------------------------------------------------
    # 1. Collect imports, classes and functions
    # --------------------------------------------------

    imported_names = set()
    imported_modules = set()

    for node in ast.walk(tree):

        if isinstance(node, ast.ImportFrom):
            imported_modules.add(node.module or "")

            for alias in node.names:
                imported_names.add(alias.asname or alias.name)

        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported_names.add(
                    alias.asname or alias.name.split(".")[0]
                )

    classes = [
        node for node in tree.body
        if isinstance(node, ast.ClassDef)
    ]

    functions = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]

    used_names = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name)
    }

    # --------------------------------------------------
    # 2. Helper functions
    # --------------------------------------------------

    def has_route_decorator(node):
        """Detect FastAPI route decorators."""

        for decorator in node.decorator_list:

            if isinstance(decorator, ast.Call):
                decorator = decorator.func

            if isinstance(decorator, ast.Attribute):
                if decorator.attr.lower() in {
                    "get", "post", "put", "delete",
                    "patch", "options", "head"
                }:
                    return True

        return False

    def inherits_from_base(class_node, base_name):
        """Check whether a class inherits from a given base."""

        for base in class_node.bases:

            if isinstance(base, ast.Name):
                if base.id == base_name:
                    return True

            elif isinstance(base, ast.Attribute):
                if base.attr == base_name:
                    return True

        return False

    # --------------------------------------------------
    # 3. Validate database.py
    # --------------------------------------------------

    if path.name == "database.py":

        forbidden_names = {
            "FastAPI",
            "APIRouter",
            "BaseModel",
            "HTTPException",
        }

        if forbidden_names & imported_names:
            raise ValueError(
                f"{file_path}: Database configuration must not "
                "contain FastAPI routes or Pydantic schemas."
            )

        if "create_engine" in used_names and "create_engine" not in imported_names:
            raise ValueError(
                f"{file_path}: create_engine is used but not imported."
            )

        for class_node in classes:
            if inherits_from_base(class_node, "Base"):
                raise ValueError(
                    f"{file_path}: ORM models must not be defined "
                    "inside database.py."
                )

        if any(has_route_decorator(func) for func in functions):
            raise ValueError(
                f"{file_path}: API routes are forbidden in database.py."
            )

    # --------------------------------------------------
    # 4. Validate models/
    # --------------------------------------------------

    if "models" in path.parts:

        if (
            "declarative_base" in content
            or "Base = Base" in content
        ):
            raise ValueError(
                f"{file_path}: Models must import Base from app.database. "
                "They must not create or redefine their own Base."
            )

        if "from app.database import Base" not in content:
            raise ValueError(
                f"{file_path}: Missing "
                "'from app.database import Base'."
            )

        forbidden_names = {
            "FastAPI",
            "APIRouter",
            "BaseModel",
            "Depends",
            "HTTPException",
        }

        if forbidden_names & imported_names:
            raise ValueError(
                f"{file_path}: ORM models must not contain "
                "FastAPI routes or Pydantic schemas."
            )

        if any(has_route_decorator(func) for func in functions):
            raise ValueError(
                f"{file_path}: API routes are forbidden in model files."
            )

        for class_node in classes:
            if inherits_from_base(class_node, "BaseModel"):
                raise ValueError(
                    f"{file_path}: Pydantic schemas are forbidden "
                    "in ORM model files."
                )

        # Check commonly used SQLAlchemy names.

        sqlalchemy_names = {
            "Column",
            "Integer",
            "String",
            "Text",
            "Boolean",
            "DateTime",
            "Float",
            "ForeignKey",
            "relationship",
        }

        missing_imports = (
            sqlalchemy_names & used_names
        ) - imported_names

        if missing_imports:
            raise ValueError(
                f"{file_path}: Missing SQLAlchemy imports: "
                f"{', '.join(sorted(missing_imports))}"
            )

        if (
            "datetime" in used_names
            and "datetime" not in imported_names
        ):
            raise ValueError(
                f"{file_path}: datetime is used but not imported."
            )

    # --------------------------------------------------
    # 5. Validate schemas/
    # --------------------------------------------------

    if "schemas" in path.parts:

        forbidden_modules = {
            "fastapi",
            "sqlalchemy",
        }

        if forbidden_modules & imported_modules:
            raise ValueError(
                f"{file_path}: Pydantic schemas must not import "
                "FastAPI or SQLAlchemy."
            )

        forbidden_names = {
            "FastAPI",
            "APIRouter",
            "Depends",
            "HTTPException",
            "Column",
            "create_engine",
            "declarative_base",
        }

        if forbidden_names & imported_names:
            raise ValueError(
                f"{file_path}: Forbidden framework or database "
                "components in schema files."
            )

        if functions:
            raise ValueError(
                f"{file_path}: Schema files must define data schemas, "
                "not application functions or API endpoints."
            )

        local_schema_classes = {
            class_node.name for class_node in classes
        }

        has_base_model = False

        for class_node in classes:

            valid_inheritance = False

            for base in class_node.bases:

                if isinstance(base, ast.Name):

                    if base.id == "BaseModel":
                        valid_inheritance = True
                        has_base_model = True

                    elif base.id in local_schema_classes:
                        valid_inheritance = True

                elif isinstance(base, ast.Attribute):

                    if base.attr == "BaseModel":
                        valid_inheritance = True
                        has_base_model = True

            if not valid_inheritance:
                raise ValueError(
                    f"{file_path}: Class '{class_node.name}' "
                    "must inherit from BaseModel or another local schema."
                )

        if not has_base_model:
            raise ValueError(
                f"{file_path}: At least one schema class must "
                "inherit directly from BaseModel."
            )


    # --------------------------------------------------
    # 6. Validate routers/
    # --------------------------------------------------

    if "routers" in path.parts or "routes" in path.parts:

        if "FastAPI" in imported_names:
            raise ValueError(
                f"{file_path}: Routers must use APIRouter, "
                "not create a FastAPI application."
            )

        for class_node in classes:

            if inherits_from_base(class_node, "Base"):
                raise ValueError(
                    f"{file_path}: ORM models must be imported, "
                    "not redefined in router files."
                )

            if inherits_from_base(class_node, "BaseModel"):
                raise ValueError(
                    f"{file_path}: Pydantic schemas must be imported, "
                    "not redefined in router files."
                )

    # --------------------------------------------------
    # 7. Validate main.py
    # --------------------------------------------------

    if path.name == "main.py":

        forbidden_names = {
            "declarative_base",
            "BaseModel",
            "Column",
            "Depends",
        }

        if forbidden_names & imported_names:
            raise ValueError(
                f"{file_path}: main.py must assemble existing "
                "components, not redefine database models or schemas."
            )

        for class_node in classes:

            if (
                inherits_from_base(class_node, "Base")
                or inherits_from_base(class_node, "BaseModel")
            ):
                raise ValueError(
                    f"{file_path}: Model and schema classes "
                    "are forbidden in main.py."
                )

        if any(has_route_decorator(func) for func in functions):
            raise ValueError(
                f"{file_path}: CRUD endpoints must be implemented "
                "inside router files, not main.py."
            )

async def repair_backend_file(
    file_path: str,
    content: str,
    error: str,
    requirements: str,
    architecture: dict,
    backend_framework: str,
    generated_files: dict[str, str] | None = None,
) -> str:
    """Ask Ollama to repair an invalid backend file."""
    generated_files = generated_files or {}

    previous_files_context = "\n\n".join(
        f"""
FILE: {previous_path}

CONTENT:
{previous_content}
"""
        for previous_path, previous_content in generated_files.items()
    )

    if not previous_files_context:
        previous_files_context = "No previous files have been generated."
    prompt = f"""
You are a senior Python backend engineer.

Your task is to FIX an existing Python file.

FILE PATH:
{file_path}

FILE RESPONSIBILITY:
{get_file_responsibility(file_path)}

REQUIREMENTS:
{requirements}

APPROVED ARCHITECTURE:
{json.dumps(architecture, indent=2)}

FRAMEWORK:
{backend_framework}

PREVIOUSLY GENERATED FILES:
{previous_files_context}

CURRENT CODE:
{content}

VALIDATION ERROR:
{error}

RULES:
1. Fix the reported validation error.
2. Respect the responsibility of this file.
3. Reuse classes, functions and variables from previously generated files.
4. Do not redefine components that already exist in other files.
5. Preserve valid existing functionality.
6. Use imports that match the actual previously generated files.
7. Do not introduce unnecessary dependencies.
8. Modify only the current file.
9. Return ONLY Python source code.
10. No Markdown fences.
11. No explanations.
"""


    response = await ollama_client.generate(
        prompt,
        num_predict=2048
    )

    content = response.strip()

    # Extract only the Python code if Markdown is returned.
    if content.startswith("```"):
        first_newline = content.find("\n")
        closing_fence = content.find("\n```", first_newline + 1)

        if first_newline == -1 or closing_fence == -1:
            raise ValueError("Malformed repair response.")

        content = content[first_newline + 1:closing_fence].strip()

# Deterministic cleanup for SQLAlchemy model Base imports.
    if "models" in PurePosixPath(file_path).parts:
        lines = content.splitlines()

        cleaned_lines = []

        for line in lines:
            # Remove incorrect declarative_base imports.
            if "declarative_base" in line:
                continue

            # Remove redundant Base = Base assignments.
            if line.strip().startswith("Base = Base"):
                continue

            cleaned_lines.append(line)

        content = "\n".join(cleaned_lines).strip()


        # Ensure the shared Base import exists.
        if "from app.database import Base" not in content:
            content = "from app.database import Base\n\n" + content

        # Automatically restore missing SQLAlchemy imports.
        tree = ast.parse(content)

        imported_names = set()

        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    imported_names.add(alias.asname or alias.name)

            elif isinstance(node, ast.Import):
                for alias in node.names:
                    imported_names.add(
                        alias.asname or alias.name.split(".")[0]
                    )

        sqlalchemy_names = {
            "Column",
            "Integer",
            "String",
            "Text",
            "Boolean",
            "DateTime",
            "Float",
            "ForeignKey",
            "relationship",
        }

        used_names = {
            node.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Name)
        }

        missing_imports = (
            sqlalchemy_names & used_names
        ) - imported_names

        if missing_imports:
            import_line = (
                "from sqlalchemy import "
                + ", ".join(sorted(missing_imports))
            )

            content = import_line + "\n" + content
        # Automatically restore datetime import.
        if "datetime" in used_names and "datetime" not in imported_names:
            content = "from datetime import datetime\n" + content

    if not content:
        raise ValueError("Repair returned empty code.")

    return content




def validate_backend_file_plan(planned_files: list[str]) -> None:
    """Validate the backend file plan before generation."""

    normalized_paths = [
        str(PurePosixPath(path))
        for path in planned_files
    ]

    # 1. Reject absolute and unsafe paths.
    for path in planned_files:
        file_path = PurePosixPath(path)

        if file_path.is_absolute() or ".." in file_path.parts:
            raise ValueError(f"Unsafe backend file path: {path}")

        if not path.startswith("app/") and path != "requirements.txt":
            raise ValueError(
                f"Backend file must be inside app/: {path}"
            )

    # 2. Validate allowed file extensions.
    for path in normalized_paths:
        file_path = PurePosixPath(path)

        if file_path.suffix != ".py" and path != "requirements.txt":
            raise ValueError(
                f"Unsupported backend file type: {path}"
            )

    # 3. Detect duplicate paths.
    if len(normalized_paths) != len(set(normalized_paths)):
        raise ValueError(
            "Backend file plan contains duplicate file paths."
        )

    # 4. Require main.py.
    if "app/main.py" not in normalized_paths:
        raise ValueError(
            "Backend file plan is invalid: missing app/main.py."
        )

    # 5. Require a router directly inside routers/ or routes/.
    has_router = any(
        len(PurePosixPath(path).parts) == 3
        and PurePosixPath(path).parts[0] == "app"
        and PurePosixPath(path).parts[1] in ("routers", "routes")
        and PurePosixPath(path).suffix == ".py"
        for path in normalized_paths
    )

    if not has_router:
        raise ValueError(
            "Backend file plan is invalid: "
            "missing Python router file in app/routers/ or app/routes/."
        )

    print("Backend file plan validation passed.")
def file_priority(file_path: str) -> int:
    path = PurePosixPath(file_path)

    if path.name == "requirements.txt":
        return 0
    if path.name == "database.py":
        return 1
    if "models" in path.parts:
        return 2
    if "schemas" in path.parts:
        return 3
    if "crud" in path.parts:
        return 4
    if "services" in path.parts:
        return 5
    if "routers" in path.parts or "routes" in path.parts:
        return 6
    if path.name == "main.py":
        return 7

    return 8


async def generate_backend_project(
    requirements: str,
    architecture: dict,
    backend_framework: str,
) -> dict[str, str]:
    """
    Generate a complete backend project file by file.
    Each file is validated and repaired when necessary.
    """

    print("\n========== BACKEND PROJECT GENERATION ==========")

    # 1. Plan the required files.
    planned_files = await plan_backend_files(
        requirements=requirements,
        architecture=architecture,
        backend_framework=backend_framework,
    )

    print("\nPlanned files:")
    for file_path in planned_files:
        print(f" - {file_path}")
    # 1.5 Validate the planned files.
    validate_backend_file_plan(planned_files)
    # 2. Order files by dependency.


    ordered_files = sorted(
        planned_files,
        key=file_priority,
    )

    # 3. Generate and validate each file.
    generated_files = {}

    for index, file_path in enumerate(ordered_files, start=1):

        print(
            f"\n========== FILE {index}/{len(ordered_files)} "
            f": {file_path} =========="
        )

        content = await generate_backend_file(
            file_path=file_path,
            requirements=requirements,
            architecture=architecture,
            backend_framework=backend_framework,
            generated_files=generated_files,
        )

        generated_files[file_path] = content

        print(f"Successfully generated: {file_path}")
    # 4. Validate the complete backend.
    validate_backend_project(generated_files)
    # 4. Return the complete backend as a dictionary.
    print("\n========== BACKEND GENERATION COMPLETED ==========")
    print(f"Total files generated: {len(generated_files)}")

    return generated_files


def validate_backend_project(generated_files: dict[str, str]) -> None:
    """
    Validate imports and consistency across the generated backend files.
    """

    print("\n========== GLOBAL BACKEND VALIDATION ==========")

    # 1. Build a map of Python modules.
    module_files = {}

    for file_path, content in generated_files.items():

        if not file_path.endswith(".py"):
            continue

        module_name = (
            file_path
            .removesuffix(".py")
            .replace("/", ".")
        )

        module_files[module_name] = {
            "path": file_path,
            "content": content,
            "tree": ast.parse(content),
        }
    # 1.5 Validate each Python file individually.
    for file_path, content in generated_files.items():

        if not file_path.endswith(".py"):
            continue

        try:
            validate_backend_file(file_path, content)

        except (ValueError, SyntaxError) as exc:
            raise ValueError(
                f"Individual file validation failed: {exc}"
            ) from exc
    # 2. Collect exported names from each module.
    module_exports = {}

    for module_name, module_info in module_files.items():

        exports = set()
        tree = module_info["tree"]

        for node in tree.body:

            if isinstance(
                node,
                (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                exports.add(node.name)

            elif isinstance(node, (ast.Assign, ast.AnnAssign)):

                targets = (
                    node.targets
                    if isinstance(node, ast.Assign)
                    else [node.target]
                )

                for target in targets:

                    if isinstance(target, ast.Name):
                        exports.add(target.id)

            elif isinstance(node, ast.ImportFrom):

                for alias in node.names:
                    if alias.name != "*":
                        exports.add(alias.asname or alias.name)

            elif isinstance(node, ast.Import):

                for alias in node.names:
                    exports.add(
                        alias.asname or alias.name.split(".")[0]
                    )

        module_exports[module_name] = exports


    # 3. Validate imports between generated modules.
    for module_name, module_info in module_files.items():

        tree = module_info["tree"]
        file_path = module_info["path"]

        for node in ast.walk(tree):

            if isinstance(node, ast.ImportFrom):

                imported_module = node.module or ""

                # Resolve relative imports.
                if node.level > 0:

                    current_package = module_name.split(".")[:-1]

                    if node.level > len(current_package):
                        raise ValueError(
                            f"{file_path}: Invalid relative import."
                        )

                    package_parts = current_package[
                        :len(current_package) - node.level + 1
                    ]

                    if imported_module:
                        package_parts.extend(
                            imported_module.split(".")
                        )

                    imported_module = ".".join(package_parts)

                # Validate only modules generated in this project.
                # Validate internal application modules.
                if imported_module.startswith("app."):

                    if imported_module not in module_files:
                        raise ValueError(
                            f"{file_path}: Internal module '{imported_module}' "
                            "does not exist in the generated backend."
                        )

                    available_names = module_exports[imported_module]

                    for alias in node.names:

                        if alias.name == "*":
                            continue

                        if alias.name not in available_names:
                            raise ValueError(
                                f"{file_path}: Import error. "
                                f"'{alias.name}' does not exist in "
                                f"'{imported_module}'."
                            )

                    continue





            elif isinstance(node, ast.Import):

                for alias in node.names:

                    imported_module = alias.name

                    if imported_module.startswith("app."):

                        if imported_module not in module_files:
                            raise ValueError(
                                f"{file_path}: Internal module "
                                f"'{imported_module}' does not exist "
                                "in the generated backend."
                            )
    # 4. Detect duplicate ORM model definitions.
    model_definitions = {}

    for module_name, module_info in module_files.items():

        if "models" not in module_info["path"].split("/"):
            continue

        for node in module_info["tree"].body:

            if isinstance(node, ast.ClassDef):

                if node.name in model_definitions:
                    raise ValueError(
                        f"Duplicate model '{node.name}' found in "
                        f"{model_definitions[node.name]} and "
                        f"{module_info['path']}."
                    )

                model_definitions[node.name] = module_info["path"]

    # 5. Validate that database.py does not redefine models.
    database_info = module_files.get("app.database")

    if database_info:

        for node in database_info["tree"].body:

            if isinstance(node, ast.ClassDef):

                if node.name in model_definitions:
                    raise ValueError(
                        f"Model '{node.name}' is defined in both "
                        "database.py and a model file."
                    )

    print("All generated module imports are consistent.")
    print("No duplicate ORM models detected.")
    print("GLOBAL BACKEND VALIDATION PASSED.")
