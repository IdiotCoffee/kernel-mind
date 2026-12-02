from kernel_mind.parser.python.parser import parse_python_file


def test_parse_referenced_module_level_callable_alias(tmp_path):
    source = """\
from package import um
reducer = um.add.reduce

def total(values, axis=None):
    return reducer(values, axis)
"""
    file_path = tmp_path / "sample.py"
    file_path.write_text(source)

    chunks = parse_python_file(str(file_path), str(tmp_path))
    binding = next(chunk for chunk in chunks if chunk.type == "binding")

    assert binding.fqn == "sample.reducer"
    assert binding.code == "reducer = um.add.reduce"
    assert binding.start_line == 2


def test_parse_ignores_unreferenced_module_alias(tmp_path):
    source = """\
unused = package.helper

def total(values):
    return sum(values)
"""
    file_path = tmp_path / "sample.py"
    file_path.write_text(source)

    chunks = parse_python_file(str(file_path), str(tmp_path))

    assert not any(chunk.type == "binding" for chunk in chunks)
