from __future__ import annotations

import ctypes
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

_ProgressFn = ctypes.CFUNCTYPE(
    None,
    ctypes.c_char_p,
    ctypes.c_int,
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_uint,
    ctypes.c_char_p,
    ctypes.c_void_p,
)


def _find_library_path() -> Path:
    package_root = Path(__file__).resolve().parent
    candidates = sorted(package_root.glob("_tides_native.*"))
    if not candidates:
        raise FileNotFoundError("Could not locate the packaged tides native library.")
    return candidates[0]


@lru_cache(maxsize=1)
def _load_library() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(_find_library_path()))
    lib.tides_run_json.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.tides_run_json.restype = ctypes.c_int
    lib.tides_run_json_with_progress.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        _ProgressFn,
        ctypes.c_void_p,
    ]
    lib.tides_run_json_with_progress.restype = ctypes.c_int
    lib.tides_free_string.argtypes = [ctypes.c_void_p]
    lib.tides_free_string.restype = None
    return lib


def invoke_native(
    request: dict[str, Any],
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    lib = _load_library()
    response_ptr = ctypes.c_void_p()
    error_ptr = ctypes.c_void_p()
    payload = json.dumps(request).encode("utf-8")
    callback_error: BaseException | None = None
    progress_bridge = None
    if progress_callback is not None:
        def _bridge(
            phase: bytes | None,
            percent: int,
            sim_time: float,
            endtime: float,
            seed: int,
            message: bytes | None,
            _user_data,
        ) -> None:
            nonlocal callback_error
            if callback_error is not None:
                return
            try:
                progress_callback(
                    {
                        "phase": (phase.decode("utf-8") if phase is not None else ""),
                        "percent": percent,
                        "sim_time": sim_time,
                        "endtime": endtime,
                        "seed": seed,
                        "message": (message.decode("utf-8") if message is not None else ""),
                    }
                )
            except BaseException as exc:
                callback_error = exc

        progress_bridge = _ProgressFn(_bridge)
        rc = lib.tides_run_json_with_progress(
            payload,
            ctypes.byref(response_ptr),
            ctypes.byref(error_ptr),
            progress_bridge,
            None,
        )
    else:
        rc = lib.tides_run_json(payload, ctypes.byref(response_ptr), ctypes.byref(error_ptr))
    try:
        if rc != 0:
            message = "Native simulation failed."
            if error_ptr.value:
                message = ctypes.string_at(error_ptr.value).decode("utf-8")
            raise RuntimeError(message)
        if not response_ptr.value:
            raise RuntimeError("Native simulation returned an empty response.")
        result = json.loads(ctypes.string_at(response_ptr.value).decode("utf-8"))
        if callback_error is not None:
            raise RuntimeError("Progress callback failed.") from callback_error
        return result
    finally:
        _ = progress_bridge
        if response_ptr.value:
            lib.tides_free_string(response_ptr)
        if error_ptr.value:
            lib.tides_free_string(error_ptr)
