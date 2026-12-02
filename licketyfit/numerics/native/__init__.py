"""C++ kernels and their array interfaces."""

import ctypes

def array_address(array):
    """Pass an array's address to a synchronous kernel while the caller holds the array."""
    return ctypes.c_void_p(array.ctypes.data)
