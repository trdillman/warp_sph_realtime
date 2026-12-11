"""Shared factory admission and device-dispatch regressions; no native GPU calls."""
import ctypes as c
from types import SimpleNamespace

import pytest

from warp_sph_realtime.render import transport as tr
from warp_sph_realtime.render import transport_vulkan as tv

BLENDER_520 = '0060916d6921eb4d46c57254609d805a2ea711917399051391a52ba14beb6327'
BLENDER_530 = '739a8167f81fc3dbcabaa448bb5335923b04c91f9a2408fd979c778e14d3d642'


@pytest.mark.parametrize('version,identity', [('1.20.0', BLENDER_530), ('1.20.0', ''), ('1.21.0', BLENDER_520)])
def test_unqualified_pair_rejected_before_native_binding(monkeypatch, version, identity):
    monkeypatch.setattr(tv.wp, '__version__', version)
    def forbidden(*args, **kwargs):
        pytest.fail('unqualified pair reached native binding')
    monkeypatch.setattr(tv, 'BlenderVulkanNative', forbidden)
    with pytest.raises(tr.RecoverableTransportError):
        tv.create(SimpleNamespace(identity={'exe_sha256': identity}), 1, window=1)


@pytest.mark.parametrize('version,identity', [('1.19.0', BLENDER_520), ('1.19.0', BLENDER_530), ('1.20.0', BLENDER_520)])
def test_qualified_pair_reaches_factory_without_changing_arguments(monkeypatch, version, identity):
    monkeypatch.setattr(tv.wp, '__version__', version)
    resolved = SimpleNamespace(identity={'exe_sha256': identity})
    native, ops, result = object(), object(), object()
    monkeypatch.setattr(tv, 'BlenderVulkanNative', lambda r, d: native if r is resolved and d == 'cuda:0' else None)
    monkeypatch.setattr(tv, 'WarpOps', lambda d: ops if d == 'cuda:0' else None)
    def create(n, o, count, **kwargs):
        assert (n, o, count) == (native, ops, 7)
        assert kwargs == {'window': 13, 'max_count': 99, 'allow_other_windows': True}
        return result
    monkeypatch.setattr(tv, 'VulkanInteropTransport', create)
    assert tv.create(resolved, 7, window=13, max_count=99, allow_other_windows=True) is result


@pytest.mark.parametrize('dispatch', ['direct', 'device', 'null'])
def test_fence_query_uses_exact_device_dispatch_with_zero_timeout(dispatch):
    backend, fence = c.create_string_buffer(96), c.create_string_buffer(48)
    backend_address, fence_address = c.addressof(backend), c.addressof(fence)
    tv.P.from_address(backend_address).value = 101
    tv.P.from_address(fence_address).value = 202
    device = backend_address + 8
    tv.P.from_address(device).value = 303
    tv.U.from_address(device + 8).value = 404
    tv.U.from_address(fence_address + 8).value = 505
    c.c_ubyte.from_address(fence_address + 16).value = 1
    calls = []
    def wait(vk_device, info, timeout):
        data = c.cast(info, c.POINTER(tv._WaitInfo)).contents
        calls.append((vk_device, data.s_type, data.semaphore_count, data.semaphores[0], data.values[0], timeout))
        return tv.VK_TIMEOUT
    wait_type = c.CFUNCTYPE(c.c_int, tv.P, c.POINTER(tv._WaitInfo), tv.U)
    callback = wait_type(wait)
    tv.P.from_address(device + 16).value = c.cast(callback, tv.P).value if dispatch != 'null' else None
    native = object.__new__(tv.BlenderVulkanNative)
    native._backend = lambda: backend_address
    native._data = {'VKBackend_vtable': 101, 'VKFence_vtable': 202}
    native._backend_device, native._vk_device, native._vk_semaphore = 8, 0, 8
    native._fence_value, native._fence_signalled = 8, 16
    native._enums = {'VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO': 77}
    native._wait = callback if dispatch == 'direct' else None
    native._wait_type, native._vk_wait_fn_off = wait_type, 16
    if dispatch == 'null':
        with pytest.raises(tr.FatalTransportError, match='dispatch pointer is null'):
            native.fence_query(fence_address)
        assert calls == []
    else:
        assert native.fence_query(fence_address) == tv.VK_TIMEOUT
        assert calls == [(303, 77, 1, 404, 505, 0)]
