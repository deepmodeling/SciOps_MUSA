"""Check the native sciops library with MUSA device tensors."""

import ctypes
import os
from pathlib import Path

import torch
import torch_musa  # noqa: F401 - registers the MUSA device with PyTorch


def load_library() -> ctypes.CDLL:
    default = Path(__file__).resolve().parents[1] / "build_musa" / "libsciops.so"
    library = ctypes.CDLL(os.environ.get("SCIOPS_LIBRARY", str(default)))
    ptr = ctypes.c_void_p
    library.sciops_gemm_musa.argtypes = [ptr, ptr, ptr, ctypes.c_size_t,
                                         ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int]
    library.sciops_gemm_musa.restype = ctypes.c_int
    library.sciops_axpy_musa.argtypes = [ctypes.c_float, ptr, ptr, ptr, ctypes.c_size_t]
    library.sciops_axpy_musa.restype = ctypes.c_int
    return library


def main() -> None:
    library = load_library()
    count = torch.musa.device_count()
    if count == 0:
        raise RuntimeError("No MUSA device is available")
    device_index = torch.musa.current_device()
    properties = torch.musa.get_device_properties(device_index)
    print(f"PyTorch: {torch.__version__}")
    print(f"torch_musa: {getattr(torch_musa, '__version__', 'unknown')}")
    print(f"MUSA devices: {count}; selected: {device_index}")
    print(f"Device name: {properties.name}")
    print(f"Device properties: {properties}")

    device = torch.device(f"musa:{device_index}")
    for dtype in (torch.float16, torch.bfloat16):
        a = torch.tensor([[1, 2], [3, 4]], device=device, dtype=dtype)
        b = torch.tensor([[5, 6], [7, 8]], device=device, dtype=dtype)
        result = torch.empty((2, 2), device=device, dtype=dtype)
        status = library.sciops_gemm_musa(a.data_ptr(), b.data_ptr(), result.data_ptr(),
                                          2, 2, 2, 0 if dtype == torch.float16 else 1)
        if status:
            raise RuntimeError(f"sciops_gemm_musa failed: {status}")
        expected = torch.tensor([[17, 23], [39, 53]], dtype=dtype)
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
        print(f"GEMM {dtype}: PASS ({result.device}, {result.dtype})")

    x = torch.tensor([1, 2, 3], device=device, dtype=torch.float32)
    y = torch.tensor([4, 5, 6], device=device, dtype=torch.float32)
    result = torch.empty_like(x)
    status = library.sciops_axpy_musa(2.0, x.data_ptr(), y.data_ptr(),
                                      result.data_ptr(), x.numel())
    if status:
        raise RuntimeError(f"sciops_axpy_musa failed: {status}")
    expected = torch.tensor([6, 9, 12], dtype=torch.float32)
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
    print(f"AXPY float32: PASS ({result.device}, {result.dtype})")
    torch.musa.synchronize()


if __name__ == "__main__":
    main()
