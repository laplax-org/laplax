# Copyright 2022 DeepMind Technologies Limited. All Rights Reserved.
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
# Modified for Laplax: retain only the utility definitions used by the graph matcher.
"""Small subset of KFAC-JAX utils/types.py and utils/misc.py."""

import itertools
from typing import Callable, Mapping, Sequence, TypeVar

import jax

T = TypeVar("T")
Array = jax.Array
PyTree = T | Sequence["PyTree[T]"] | Mapping[str, "PyTree[T]"]
ArrayTree = PyTree[Array]
FuncAux = dict[str, ArrayTree]
PyTreeDef = jax.tree_util.PyTreeDef
FuncArgs = Sequence[ArrayTree]
FuncOuts = Array | tuple[Array, FuncAux]
Func = Callable[..., FuncOuts]
S = TypeVar("S", bound=Sequence)


def filter_sequence(
    unfiltered_sequence: S,
    bool_sequence: Sequence[bool]
) -> S:

  filtered = itertools.compress(unfiltered_sequence, bool_sequence)

  return tuple(filtered) if isinstance(  # pyrefly: ignore[bad-return]
      unfiltered_sequence, tuple) else list(filtered)
