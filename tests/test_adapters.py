"""Comprehensive unit tests for language adapters and registry."""

from pathlib import Path
import pytest

from codesage.language_adapters import (
    DartAdapter,
    FallbackAdapter,
    JavaAdapter,
    JavaScriptAdapter,
    LanguageAdapterRegistry,
    PythonAdapter,
    TypeScriptAdapter,
    default_registry,
)


def test_registry_extension_mapping():
    """Verify registry correctly resolves adapters by extension and language."""
    reg = LanguageAdapterRegistry()
    assert isinstance(reg.get_adapter_for_path("main.py"), PythonAdapter)
    assert isinstance(reg.get_adapter_for_path("server.js"), JavaScriptAdapter)
    assert isinstance(reg.get_adapter_for_path("index.ts"), TypeScriptAdapter)
    assert isinstance(reg.get_adapter_for_path("app.tsx"), TypeScriptAdapter)
    assert isinstance(reg.get_adapter_for_path("widget.dart"), DartAdapter)
    assert isinstance(reg.get_adapter_for_path("Service.java"), JavaAdapter)
    assert isinstance(reg.get_adapter_for_path("main.go"), FallbackAdapter)
    assert isinstance(reg.get_adapter_for_path("script.rs"), FallbackAdapter)


def test_python_adapter_extraction():
    """Verify Python AST extraction: classes, methods, functions, imports, inheritance."""
    py_code = """
import os
from math import sqrt, pi as PI
from .utils import helper

class Animal:
    def speak(self) -> str:
        return '...'

class Dog(Animal):
    def __init__(self, name: str):
        self.name = name

    def speak(self) -> str:
        return f'{self.name} barks'

def top_function(x: int) -> int:
    d = Dog('Rex')
    return d.speak()
"""
    adapter = PythonAdapter()
    units, status, warnings = adapter.extract_code_units("zoo.py", py_code)
    assert status == "success"
    names = [u.symbol_name for u in units]
    types = [u.unit_type for u in units]

    assert "Animal" in names and "Dog" in names
    assert "speak" in names and "__init__" in names
    assert "top_function" in names
    assert "class" in types and "method" in types and "function" in types

    # Test imports
    imports = adapter.extract_imports("zoo.py", py_code)
    import_targets = [i.import_target for i in imports]
    assert "os" in import_targets
    assert "math" in import_targets
    assert "utils" in import_targets

    # Test inheritance
    inherits = adapter.extract_inheritance(units, py_code)
    dog_inh = [h for h in inherits if h.sub_class == "Dog"]
    assert len(dog_inh) == 1
    assert "Animal" in dog_inh[0].base_classes


def test_javascript_adapter_extraction():
    """Verify JavaScript CommonJS and ESM imports, classes, and methods."""
    js_code = """
const { helper } = require('./utils');
import express from 'express';
import { Router } from 'express';

class BaseController {
    handle(req, res) {
        res.send('ok');
    }
}

class ApiController extends BaseController {
    getUser() {
        return helper();
    }
}

export const runServer = () => {
    return new ApiController();
};
"""
    adapter = JavaScriptAdapter()
    units, status, warnings = adapter.extract_code_units("api.js", js_code)
    assert status == "success"
    names = [u.symbol_name for u in units]
    assert "BaseController" in names
    assert "ApiController" in names
    assert "handle" in names
    assert "getUser" in names
    assert "runServer" in names

    # Imports
    imports = adapter.extract_imports("api.js", js_code)
    targets = [i.import_target for i in imports]
    assert "./utils" in targets
    assert "express" in targets

    # Inheritance
    inherits = adapter.extract_inheritance(units, js_code)
    assert len(inherits) == 1
    assert inherits[0].sub_class == "ApiController"
    assert inherits[0].base_classes == ["BaseController"]


def test_typescript_adapter_extraction():
    """Verify TypeScript AST extraction: interfaces, types, enums, classes, methods."""
    ts_code = """
import type { Request, Response } from 'express';
import { BaseConfig } from './config';

export interface UserDTO {
    id: string;
    username: string;
}

export type ID = string | number;

export enum Status {
    Active = 'ACTIVE',
    Pending = 'PENDING'
}

export class UserService extends BaseConfig implements UserDTO {
    id: string = '1';
    username: string = 'admin';

    findUser(userId: ID): UserDTO {
        return { id: this.id, username: this.username };
    }
}

export const calculateHash = (data: string): string => {
    return data + '_hash';
};
"""
    adapter = TypeScriptAdapter()
    units, status, warnings = adapter.extract_code_units("user.ts", ts_code)
    assert status == "success"
    names = [u.symbol_name for u in units]
    types = [u.unit_type for u in units]

    assert "UserDTO" in names
    assert "ID" in names
    assert "Status" in names
    assert "UserService" in names
    assert "findUser" in names
    assert "calculateHash" in names

    assert "interface" in types
    assert "type" in types
    assert "enum" in types
    assert "class" in types
    assert "method" in types
    assert "function" in types

    # Imports
    imports = adapter.extract_imports("user.ts", ts_code)
    targets = [i.import_target for i in imports]
    assert "express" in targets
    assert "./config" in targets

    # Inheritance & Implementation
    inherits = adapter.extract_inheritance(units, ts_code)
    extends_rel = [h for h in inherits if not h.is_interface_implementation]
    impl_rel = [h for h in inherits if h.is_interface_implementation]

    assert len(extends_rel) >= 1
    assert extends_rel[0].sub_class == "UserService"
    assert extends_rel[0].base_classes == ["BaseConfig"]

    assert len(impl_rel) >= 1
    assert impl_rel[0].sub_class == "UserService"
    assert "UserDTO" in impl_rel[0].base_classes


def test_java_adapter_extraction():
    """Verify Java Tree-sitter extraction: classes, interfaces, enums, records, methods."""
    java_code = """
package com.example.service;

import java.util.List;
import com.example.model.Entity;

public class OrderService extends BaseService implements IOrderProcessor {
    private final String orderId;

    public OrderService(String orderId) {
        this.orderId = orderId;
    }

    public boolean processOrder(List<Entity> items) {
        validateItems(items);
        return true;
    }

    private void validateItems(List<Entity> items) {
    }
}

interface IOrderProcessor {
    boolean processOrder(List<Entity> items);
}

enum OrderStatus {
    PENDING, COMPLETED, CANCELLED
}
"""
    adapter = JavaAdapter()
    units, status, warnings = adapter.extract_code_units("OrderService.java", java_code)
    assert status == "success"
    names = [u.symbol_name for u in units]
    types = [u.unit_type for u in units]

    assert "OrderService" in names
    assert "processOrder" in names
    assert "validateItems" in names
    assert "IOrderProcessor" in names
    assert "OrderStatus" in names

    assert "class" in types
    assert "interface" in types
    assert "enum" in types
    assert "method" in types

    # Imports
    imports = adapter.extract_imports("OrderService.java", java_code)
    targets = [i.import_target for i in imports]
    assert "java.util.List" in targets
    assert "com.example.model.Entity" in targets

    # Inheritance
    inherits = adapter.extract_inheritance(units, java_code)
    extends_rel = [h for h in inherits if not h.is_interface_implementation and h.sub_class == "OrderService"]
    impl_rel = [h for h in inherits if h.is_interface_implementation and h.sub_class == "OrderService"]

    assert len(extends_rel) == 1
    assert extends_rel[0].base_classes == ["BaseService"]
    assert len(impl_rel) == 1
    assert "IOrderProcessor" in impl_rel[0].base_classes


def test_fallback_adapter():
    """Verify fallback adapter divides arbitrary text into deterministic line chunks."""
    rust_code = """
fn main() {
    println!("Hello, Rust!");
}
"""
    adapter = FallbackAdapter(chunk_size=2, language_name="rust")
    units, status, warnings = adapter.extract_code_units("main.rs", rust_code)
    assert status == "fallback"
    assert len(units) > 0
    for u in units:
        assert u.extraction_method == "line_chunk"
        assert u.unit_type == "line_chunk"
        assert u.language == "rust"

