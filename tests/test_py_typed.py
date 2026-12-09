"""The package ships a PEP 561 marker, so a user's type checker reads its type hints."""

from importlib.resources import files


def test_package_has_a_py_typed_marker():
    assert files("mcp_extensions_kit").joinpath("py.typed").is_file()
