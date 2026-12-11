
from app.agents.backend_developer import validate_backend_file_plan


def test_valid_plan():

    planned_files = [
        "app/main.py",
        "app/routers/task.py",
        "app/database.py",
        "app/models/task.py",
    ]

    validate_backend_file_plan(planned_files)

    print("PASS: Valid backend plan accepted.")


def test_missing_main():

    planned_files = [
        "app/routers/task.py",
        "app/database.py",
    ]

    try:
        validate_backend_file_plan(planned_files)
        raise AssertionError("Plan without main.py was accepted.")

    except ValueError as exc:

        assert "main.py" in str(exc)

        print("PASS: Plan without main.py rejected.")
        print("Reason:", exc)


def test_missing_router():

    planned_files = [
        "app/main.py",
        "app/database.py",
    ]

    try:
        validate_backend_file_plan(planned_files)
        raise AssertionError("Plan without router was accepted.")

    except ValueError as exc:

        assert "routers/" in str(exc) or "routes/" in str(exc)

        print("PASS: Plan without router rejected.")
        print("Reason:", exc)

def test_duplicate_paths():

    planned_files = [
        "app/main.py",
        "app/routers/task.py",
        "app/models/task.py",
        "app/models/task.py",
    ]

    try:
        validate_backend_file_plan(planned_files)

        raise AssertionError(
            "Duplicate file paths were accepted."
        )

    except ValueError as exc:

        assert "duplicate file paths" in str(exc).lower()

        print("PASS: Duplicate file paths rejected.")
        print("Reason:", exc)

def test_path_traversal():

    planned_files = [
        "app/main.py",
        "app/routers/task.py",
        "../../outside.py",
    ]

    try:
        validate_backend_file_plan(planned_files)

        raise AssertionError(
            "Path traversal was accepted."
        )

    except ValueError as exc:

        assert "Unsafe backend file path" in str(exc)

        print("PASS: Path traversal rejected.")
        print("Reason:", exc)


def test_file_outside_app():

    planned_files = [
        "app/main.py",
        "app/routers/task.py",
        "outside.py",
    ]

    try:
        validate_backend_file_plan(planned_files)

        raise AssertionError(
            "File outside app/ was accepted."
        )

    except ValueError as exc:

        assert "inside app/" in str(exc)

        print("PASS: File outside app/ rejected.")
        print("Reason:", exc)


def test_valid_requirements_file():

    planned_files = [
        "app/main.py",
        "app/routers/task.py",
        "requirements.txt",
    ]

    validate_backend_file_plan(planned_files)

    print("PASS: requirements.txt accepted.")


def test_unsupported_extension():

    planned_files = [
        "app/main.py",
        "app/routers/task.py",
        "app/models/task.json",
    ]

    try:
        validate_backend_file_plan(planned_files)

        raise AssertionError(
            "Unsupported file extension was accepted."
        )

    except ValueError as exc:

        assert "Unsupported backend file type" in str(exc)

        print("PASS: Unsupported file extension rejected.")
        print("Reason:", exc)
def test_absolute_path():
    planned_files = [
        "/tmp/outside.py",
        "app/main.py",
        "app/routers/task.py",
    ]

    try:
        validate_backend_file_plan(planned_files)
        raise AssertionError("Absolute path should be rejected.")
    except ValueError as exc:
        assert "Unsafe backend file path" in str(exc)

    print("PASS: Absolute path rejected.")


def test_nested_path_traversal():
    planned_files = [
        "app/main.py",
        "app/routers/task.py",
        "app/../outside.py",
    ]

    try:
        validate_backend_file_plan(planned_files)
        raise AssertionError("Nested traversal should be rejected.")
    except ValueError as exc:
        assert "Unsafe backend file path" in str(exc)

    print("PASS: Nested path traversal rejected.")
def test_requirements_inside_app_rejected():
    planned_files = [
        "app/main.py",
        "app/routers/task.py",
        "app/requirements.txt",
    ]

    try:
        validate_backend_file_plan(planned_files)
        raise AssertionError(
            "app/requirements.txt should be rejected."
        )
    except ValueError as exc:
        assert "Unsupported backend file type" in str(exc)

    print("PASS: app/requirements.txt rejected.")
def test_main_in_wrong_directory_rejected():
    planned_files = [
        "app/core/main.py",
        "app/routers/task.py",
    ]

    try:
        validate_backend_file_plan(planned_files)
        raise AssertionError(
            "main.py in the wrong directory should be rejected."
        )
    except ValueError as exc:
        assert "missing app/main.py" in str(exc)

    print("PASS: main.py in wrong directory rejected.")
def test_router_in_wrong_directory_rejected():
    planned_files = [
        "app/main.py",
        "app/modules/routers/task.py",
    ]

    try:
        validate_backend_file_plan(planned_files)
        raise AssertionError(
            "Router in wrong directory should be rejected."
        )
    except ValueError as exc:
        assert "missing Python router file" in str(exc)

    print("PASS: Router in wrong directory rejected.")
def test_nested_router_directory_rejected():
    planned_files = [
        "app/main.py",
        "app/routers/admin/task.py",
    ]

    try:
        validate_backend_file_plan(planned_files)
        raise AssertionError(
            "Nested router directory should be rejected."
        )
    except ValueError as exc:
        assert "missing Python router file" in str(exc)

    print("PASS: Nested router directory rejected.")
if __name__ == "__main__":

    test_valid_plan()
    test_missing_main()
    test_missing_router()
    test_duplicate_paths()
    test_path_traversal()
    test_file_outside_app()
    test_valid_requirements_file()
    test_unsupported_extension()
    test_absolute_path()
    test_nested_path_traversal()
    test_requirements_inside_app_rejected()
    test_main_in_wrong_directory_rejected()
    test_router_in_wrong_directory_rejected()
    test_nested_router_directory_rejected()
    print("\nALL BACKEND FILE PLAN TESTS PASSED!")
from app.agents.backend_developer import file_priority


def test_file_priority():
    assert file_priority("requirements.txt") == 0
    assert file_priority("app/database.py") == 1
    assert file_priority("app/models/task.py") == 2
    assert file_priority("app/schemas/task.py") == 3
    assert file_priority("app/crud/task.py") == 4
    assert file_priority("app/services/task.py") == 5
    assert file_priority("app/routers/task.py") == 6
    assert file_priority("app/main.py") == 7
    assert file_priority("app/utils/helpers.py") == 8