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

"""torch.compile for small functions, with the backend the engine was started with.

Upstream vLLM compiles its small functions with ``backend=current_platform.simple_compile_backend``,
which ``NPUPlatform`` sets to ``"eager"``. The functions decorated here follow
``compilation_config.backend`` instead. Left empty, vLLM fills that field with the platform's
default compile backend, which on NPU is vllm-ascend's own whole-model compiler and not a
``torch.compile`` backend, so nothing is compiled;
``--compilation-config '{"backend": "inductor"}'`` compiles them with Inductor. Under Breakable
graphs the whole-model compilation is off (``CompilationMode.NONE``) and these functions are the
only code it compiles.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import torch
from vllm.config import CompilationMode, VllmConfig, get_current_vllm_config_or_none
from vllm.platforms import current_platform


def _compile_backend(vllm_config: VllmConfig) -> str | None:
    """The torch.compile backend such functions get under this engine; None runs them as written."""
    compilation_config = vllm_config.compilation_config
    if compilation_config.mode != CompilationMode.NONE:
        return None  # the whole-model compilation is on and covers them
    backend = compilation_config.backend
    if backend in ("", "eager", current_platform.get_compile_backend()):
        return None  # not requested: eager, or the platform default that vLLM fills in
    return backend


def torch_compile_requested() -> bool:
    """Whether the engine being built compiles the functions decorated with :func:`torch_compile`.

    The engine config is only visible while vLLM sets it (model construction, weight loading, the
    profiling run), so call it there, as ``CustomOp`` does when it decides how to dispatch.
    """
    vllm_config = get_current_vllm_config_or_none()
    return vllm_config is not None and _compile_backend(vllm_config) is not None


def torch_compile(*, dynamic: bool = True, fullgraph: bool = True) -> Callable[..., Any]:
    """Compile the function with the engine's backend; engines that ask for none run it as written.

    The backend is not known when a module is imported, so the choice between the function as
    written and its compiled version is made by the first call that sees an engine. It stands for
    the calls that see no engine, which is the forward pass.

    ``options`` deliberately has no ``maybe_disable_graph_partition()``: on NPU that option changes
    the generated kernel of functions with a reduction, and the numerics of the functions decorated
    here were checked without it.
    """

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        compiled: dict[str, Callable[..., Any]] = {}  # the torch.compile wrapper, one per backend
        call = fn  # what the wrapper runs: fn, or the compiled one
        engine = None  # the engine config that choice was made for

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            nonlocal call, engine
            vllm_config = get_current_vllm_config_or_none()
            if vllm_config is not None and vllm_config is not engine:
                engine = vllm_config
                backend = _compile_backend(vllm_config)
                call = fn
                if backend is not None:
                    if backend not in compiled:
                        compiled[backend] = torch.compile(fn, backend=backend, dynamic=dynamic, fullgraph=fullgraph)
                    call = compiled[backend]
            return call(*args, **kwargs)

        return wrapper

    return decorator
