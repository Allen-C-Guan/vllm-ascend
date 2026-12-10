#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Unit tests for vllm_ascend.compilation.torch_compile.

The engine is represented by a stub config with the two fields the switch reads, and torch.compile
is replaced by a stub that records its arguments and answers "compiled", so these tests need
neither an NPU nor a backend that is installed. The device test uses the real torch.compile with
Inductor: it needs a real NPU and is skipped on the CPU-only runners.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from vllm.config import CompilationMode, set_current_vllm_config
from vllm.platforms import current_platform

from vllm_ascend.compilation import torch_compile as torch_compile_module
from vllm_ascend.compilation.torch_compile import torch_compile, torch_compile_requested

INDUCTOR_CALL = dict(backend="inductor", dynamic=True, fullgraph=True)
# The tests that look at how the decorator calls torch.compile replace it; this one stays real.
REAL_TORCH_COMPILE = torch.compile


def _engine_config(backend: str = "inductor", mode: CompilationMode = CompilationMode.NONE) -> Any:
    return SimpleNamespace(compilation_config=SimpleNamespace(backend=backend, mode=mode))


def _double(x: torch.Tensor) -> torch.Tensor:
    return x * 2


@torch_compile()
def _double_leaf(x: torch.Tensor) -> torch.Tensor:
    return x * 2


@pytest.fixture
def compiles(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Keyword arguments of every torch.compile call made by the module under test."""

    def record(fn: Callable[..., Any], **kwargs: Any) -> Callable[..., Any]:
        calls.append(kwargs)
        return functools.wraps(fn)(lambda *args, **kw: "compiled")

    calls: list[dict] = []
    monkeypatch.setattr(torch_compile_module.torch, "compile", record)
    return calls


def test_eager_outside_an_engine(compiles: list[dict]):
    assert not torch_compile_requested()
    three = torch.tensor([3])
    assert torch_compile()(_double)(three).item() == 6
    assert _double_leaf(three).item() == 6
    assert compiles == []


def test_inductor_when_the_backend_is_requested(compiles: list[dict]):
    wrapped = torch_compile()(_double)
    assert wrapped(torch.tensor([3])).item() == 6  # before any engine: as written
    with set_current_vllm_config(_engine_config()):
        assert torch_compile_requested()
        assert wrapped(torch.tensor([3])) == "compiled"
    # The choice made while the engine was being built stands for the forward pass, which
    # runs with no engine config visible.
    assert wrapped(torch.tensor([3])) == "compiled"
    assert compiles == [INDUCTOR_CALL]


def test_eager_when_the_backend_is_eager(compiles: list[dict]):
    wrapped = torch_compile()(_double)
    with set_current_vllm_config(_engine_config(backend="eager")):
        assert not torch_compile_requested()
        assert wrapped(torch.tensor([3])).item() == 6
    assert wrapped(torch.tensor([3])).item() == 6
    assert compiles == []


def test_eager_for_the_platform_default_backend(compiles: list[dict]):
    # A launch without --compilation-config: vLLM has filled the backend with the platform's
    # default, which on NPU is vllm-ascend's own whole-model compiler, unknown to torch.compile.
    default = current_platform.get_compile_backend()
    wrapped = torch_compile()(_double)
    with set_current_vllm_config(_engine_config(backend=default)):
        assert not torch_compile_requested()
        assert wrapped(torch.tensor([3])).item() == 6
    assert wrapped(torch.tensor([3])).item() == 6
    assert compiles == []


def test_eager_when_the_whole_model_is_compiled(compiles: list[dict]):
    wrapped = torch_compile()(_double)
    with set_current_vllm_config(_engine_config(mode=CompilationMode.VLLM_COMPILE)):
        assert not torch_compile_requested()
        assert wrapped(torch.tensor([3])).item() == 6
    assert wrapped(torch.tensor([3])).item() == 6
    assert compiles == []


def test_the_choice_follows_the_latest_engine(compiles: list[dict]):
    wrapped = torch_compile()(_double)
    with set_current_vllm_config(_engine_config()):
        assert wrapped(torch.tensor([3])) == "compiled"
    with set_current_vllm_config(_engine_config(backend="eager")):
        assert wrapped(torch.tensor([3])).item() == 6
    assert wrapped(torch.tensor([3])).item() == 6
    with set_current_vllm_config(_engine_config(backend="another_backend")):
        assert wrapped(torch.tensor([3])) == "compiled"
    with set_current_vllm_config(_engine_config()):
        # Each backend gets its wrapper once.
        assert wrapped(torch.tensor([3])) == "compiled"
    assert compiles == [INDUCTOR_CALL, dict(backend="another_backend", dynamic=True, fullgraph=True)]


def test_wrapper_keeps_the_function_name():
    assert _double_leaf.__name__ == "_double_leaf"


def test_leaf_is_transparent_to_the_model_level_compile():
    # With the whole-model compilation on (mode != NONE) vLLM traces the forward with
    # fullgraph=True. The decorated function then runs as written inside that trace: no graph
    # break, and no compile of its own. (With mode NONE vLLM does not wrap the forward at all.)
    def caller(x: torch.Tensor) -> torch.Tensor:
        return _double_leaf(x) + 1

    compiled = REAL_TORCH_COMPILE(caller, backend="eager", dynamic=True, fullgraph=True)
    x = torch.tensor([3])
    assert compiled(x).item() == 7  # the regular forward pass: no engine config visible
    with set_current_vllm_config(_engine_config(mode=CompilationMode.VLLM_COMPILE)):
        assert compiled(x).item() == 7


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU is not available")
def test_compiled_leaf_matches_eager_on_npu(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    # What the NPU platform sets for an engine whose backend is inductor.
    monkeypatch.setenv("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")
    torch.npu.set_device(0)
    x = torch.randn(64, 256, dtype=torch.bfloat16, device="npu")
    torch.npu.synchronize()
    with set_current_vllm_config(_engine_config()):
        out = _double_leaf(x)
    torch.npu.synchronize()
    torch.testing.assert_close(out, _double(x), rtol=0, atol=0)
