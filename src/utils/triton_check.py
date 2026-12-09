"""Compile and run one tiny Triton kernel on the GPU (what Unsloth/vLLM do at runtime).

Importing unsloth succeeds even when Triton cannot compile (e.g. Python.h missing); training then
crashes at the first kernel. This proves compilation works. Prints TRITON_OK on success.
"""
from __future__ import annotations

import os
import sys
import sysconfig


def main() -> int:
    inc = sysconfig.get_paths()["include"]
    if not os.path.exists(os.path.join(inc, "Python.h")):
        print(f"TRITON_FAIL Python.h missing in {inc} (interpreter {sys.base_prefix})")
        return 2
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask) + tl.load(y_ptr + offs, mask=mask), mask=mask)

    n = 4096
    x = torch.randn(n, device="cuda")
    y = torch.randn(n, device="cuda")
    out = torch.empty_like(x)
    add_kernel[(triton.cdiv(n, 1024),)](x, y, out, n, BLOCK=1024)
    torch.cuda.synchronize()
    ok = torch.allclose(out, x + y)
    print(f"TRITON_OK triton {triton.__version__} result_correct={ok}" if ok else "TRITON_FAIL wrong result")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
