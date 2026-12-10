from __future__ import annotations

from rag.parsing.models import ParsedSource, ParsedSymbol
from rag.parsing.registry import default_parser_registry


def _symbols_by_name(result: ParsedSource) -> dict[str, ParsedSymbol]:
    return {symbol.qualified_name: symbol for symbol in result.symbols}


def test_java_parser_extracts_nested_classes_and_members_under_package():
    result = default_parser_registry().parse(
        """
package com.example;
public class Outer {
    private static class Nested {
        int value;
        void execute() {}
    }
    interface Contract {
        void run();
    }
}
""",
        file_path="Outer.java",
    )
    symbols = _symbols_by_name(result)

    assert result.status == "clean"
    assert result.language == "java"
    assert symbols["com.example"].symbol_kind == "namespace"
    assert symbols["com.example.Outer"].symbol_kind == "class"
    assert symbols["com.example.Outer.Nested"].symbol_kind == "class"
    assert symbols["com.example.Outer.Nested.value"].symbol_kind == "property"
    assert symbols["com.example.Outer.Nested.execute"].symbol_kind == "method"
    assert symbols["com.example.Outer.Contract"].symbol_kind == "interface"
    assert symbols["com.example.Outer.Contract.run"].symbol_kind == "method"


def test_java_parser_keeps_valid_nested_symbols_when_sibling_is_malformed():
    result = default_parser_registry().parse(
        """
package com.example;
class Good {
    class Nested { void run() {} }
}
class Broken {
""",
        file_path="Example.java",
    )
    symbols = _symbols_by_name(result)

    assert result.status == "recovered"
    assert symbols["com.example.Good"].symbol_kind == "class"
    assert symbols["com.example.Good.Nested"].symbol_kind == "class"
    assert symbols["com.example.Good.Nested.run"].symbol_kind == "method"
    assert "com.example.Broken" not in symbols


def test_csharp_parser_extracts_nested_namespaces_types_and_properties():
    result = default_parser_registry().parse(
        """
namespace Company {
    namespace Product {
        public interface IService { void Run(); }
        public class Service {
            public class Nested {}
            public string Name { get; set; }
            public void Execute() {}
        }
    }
}
""",
        file_path="Service.cs",
    )
    symbols = _symbols_by_name(result)

    assert result.status == "clean"
    assert result.language == "c_sharp"
    assert symbols["Company"].symbol_kind == "namespace"
    assert symbols["Company.Product"].symbol_kind == "namespace"
    assert symbols["Company.Product.IService"].symbol_kind == "interface"
    assert symbols["Company.Product.IService.Run"].symbol_kind == "method"
    assert symbols["Company.Product.Service"].symbol_kind == "class"
    assert symbols["Company.Product.Service.Nested"].symbol_kind == "class"
    assert symbols["Company.Product.Service.Name"].symbol_kind == "property"
    assert symbols["Company.Product.Service.Execute"].symbol_kind == "method"


def test_csharp_parser_handles_file_scoped_namespace():
    result = default_parser_registry().parse(
        """
namespace Company.Product;
public interface IService { void Run(); }
public class Service {
    public string Name { get; set; }
    public void Execute() {}
}
""",
        file_path="Service.cs",
    )
    symbols = _symbols_by_name(result)

    assert result.status == "clean"
    assert symbols["Company.Product"].symbol_kind == "namespace"
    assert symbols["Company.Product.IService"].symbol_kind == "interface"
    assert symbols["Company.Product.IService.Run"].symbol_kind == "method"
    assert symbols["Company.Product.Service.Name"].symbol_kind == "property"
    assert symbols["Company.Product.Service.Execute"].symbol_kind == "method"
