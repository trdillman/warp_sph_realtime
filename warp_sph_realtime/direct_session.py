"""Opt-in direct draw through the shared SDK: the solver computes into the buffers Blender draws.

Same interface as ``render.session.TransportSession``, so ``SimSession`` drives either. Imports no
bpy/Warp/SDK at module load. Rules this route keeps (each has a test):

* The solver never writes a buffer Blender is showing: ``tick`` hands ``produce`` only what the SDK
  says is free, and the solver emits particles ahead of time (``sim_core.lend_positions``).
* The solver gets its own memory back before the buffers go away, however they go (stop, resize,
  reset, file load, quit, add-on disable, a mid-run drop).
* Anything unavailable, unknown or failing its self-test raises ``DirectUnavailable`` before the run,
  and ``dropped`` turns true during it; the caller then uses the normal route.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from .render.transport import COMPLETED, FAILED, Capabilities, FatalTransportError, process_state

LABEL = 'Direct draw (experimental, no copy)'
_LOG = logging.getLogger(__name__)


class DirectUnavailable(Exception):
    """Direct draw cannot be used; nothing was changed. The message says why."""


class _Source:
    """What ``render.direct_renderer`` draws: the SDK's POINTS draw plus count and unit scale."""

    def __init__(self, handle, count: int, scale: float):
        self._handle, self.count, self.scale = handle, count, scale

    def draw(self, shader, advance: bool) -> bool:
        return self._handle.draw(shader, advance=advance) is not None


class DirectSession:
    """``handle`` is an SDK writable transport in ``direct`` mode; ``sdk_fatal`` its fatal error type
    and ``sdk_reason`` its process-wide restart reason."""

    is_direct = True
    is_shared_sdk = False
    retryable = False
    backend = 'VULKAN'
    label = LABEL
    positions = None

    def __init__(self, handle, solver, renderer, *, sdk_fatal: type[BaseException], sdk_reason: Callable[[], str] = lambda: '',
                 window: int = 0):
        self.handle, self.solver, self.renderer = handle, solver, renderer
        self.count = solver.num_particles
        self.reason = ''
        self.close_result = ''
        self.waits = 0
        self._draw_failure = ''
        self._window = window  # the only window that shows particles (0: not checked)
        self.transport = self  # status interface shared with TransportSession
        self._sdk_fatal, self._sdk_reason = sdk_fatal, sdk_reason
        self._committed = 0
        self._redrawn = -1
        self._source = _Source(handle, self.count, 1.0 / float(solver.unit_scale))

    def attach(self):
        """Lend the buffers to the solver and publish its current state as the first frame.
        ``DirectUnavailable`` leaves the solver with its own memory and the handle closed; any other
        failure is fatal and keeps everything referenced, like every unknown CUDA state."""
        solver, handle = self.solver, self.handle
        try:
            buffers = handle.lend(self._give_back)
            solver.lend_positions(buffers)
            handle.seed(solver.pos_sim)
            target = handle.acquire()
            if target is None:
                raise DirectUnavailable(handle.mode_reason or 'no buffer free for the first frame')
            solver.show_in(target)
            handle.commit(target)
            self._committed += 1
        except DirectUnavailable:
            if self.close() != COMPLETED:
                raise FatalTransportError(self.fatal_reason or 'direct draw could not be released') from None
            raise
        except BaseException as exc:
            process_state().quarantine.append(self)
            raise FatalTransportError(f'direct draw setup failed; CUDA state unknown: {exc}') from exc

    def _give_back(self, latest):
        """The SDK is about to free the buffers. Raising makes it keep every one of them."""
        if process_state().restart_required:
            raise RuntimeError('CUDA state is unknown; the buffers must be kept')
        self.solver.return_positions(latest)

    @property
    def dropped(self) -> str:
        """Why direct draw stopped working during the run ('' while it works)."""
        if self.close_result:
            return ''
        if self._draw_failure:
            return self._draw_failure
        return self.handle.mode_reason if self.handle.mode != 'direct' else ''

    @property
    def fatal_reason(self) -> str:
        return self._sdk_reason()

    def tick(self, produce: Callable[[Any], None], _speeds=None, _split=None) -> bool:
        """Timer: skip (never block) while no buffer is free; else the solver computes into one.
        The lent buffers hold positions only, so speeds are not shown in this mode."""
        if self.close_result or self.dropped:
            return False
        try:
            target = self.handle.acquire()
            if target is None:
                self.waits += 1
                return False
            try:
                produce(target)
                if self.solver.pos_sim is not target:
                    raise RuntimeError('the producer did not leave the new positions in the lent buffer')
            except Exception as exc:  # Warp surfaces sticky CUDA errors as plain exceptions
                raise FatalTransportError(f'solver step failed; CUDA state unknown: {exc}') from exc
            self.handle.commit(target)
        except self._sdk_fatal as exc:
            raise FatalTransportError(str(exc)) from exc
        self._committed += 1
        return True

    def take_new_frame(self) -> bool:
        """Timer: True once per newly drawable frame."""
        if self.close_result or self.dropped:
            return False
        try:
            frame = self.handle.newest_frame()
        except self._sdk_fatal as exc:
            raise FatalTransportError(str(exc)) from exc
        if frame <= self._redrawn:
            return False
        self._redrawn = frame
        return True

    def draw(self, settings) -> bool:
        if self.close_result or self.dropped:
            return False
        if self._window and _current_window() != self._window:
            return False  # another window: run no passes there at all
        try:
            return self.renderer.draw(self._source, settings)
        except self._sdk_fatal as exc:
            raise FatalTransportError(str(exc)) from exc
        except FatalTransportError:
            raise
        except Exception as exc:  # our shaders or GPU state: leave direct draw, keep the run
            self._draw_failure = f'drawing failed: {type(exc).__name__}: {exc}'
            _LOG.warning("WarpSPH direct draw %s", self._draw_failure, exc_info=exc)
            return False

    def capabilities(self) -> Capabilities:
        reason = self.fatal_reason or (f'closed: {self.close_result}' if self.close_result else self.dropped)
        return Capabilities('VULKAN_DIRECT_DRAW', True, self.count, not reason, reason)

    def close(self) -> str:
        """Idempotent. The SDK runs ``_give_back`` before it frees anything; its result is authoritative."""
        if not self.close_result:
            try:
                self.close_result = self.handle.close()
            except self._sdk_fatal:
                self.close_result = FAILED
            if self.close_result == COMPLETED:
                self.renderer.free()
                self.solver = None
        return self.close_result


def _current_window() -> int:
    import bpy

    window = bpy.context.window
    return window.as_pointer() if window is not None else 0


def open_session(solver, window: int) -> DirectSession:
    """A direct-draw session for ``solver``, or DirectUnavailable with the reason.

    The SDK is the byte-pinned one of the shared-SDK route. It runs its own exact-build lookup and
    pixel self-test; only its ``direct`` mode is used, its texture fallback is closed again."""
    from .render.direct_renderer import DirectRenderer
    from .sdk_dependency import validate_environment
    from .warp_installer import ensure_installed_warp_on_path

    try:
        ensure_installed_warp_on_path()
        validate_environment()
        if _current_window() != window:
            raise RuntimeError('direct draw starts from its own window')
        import importlib

        api = importlib.import_module('blender_vulkan_interop.api')
        transport = importlib.import_module('blender_vulkan_interop._impl.transport')
    except Exception as exc:  # no SDK in this build, another Blender or backend: nothing native ran
        raise DirectUnavailable(str(exc)) from exc
    state = transport.process_state()
    if state.restart_required:
        raise FatalTransportError(state.restart_required)
    try:
        handle = api.create_transport(solver.num_particles, direct_draw=True, writable=True)
    except transport.RecoverableTransportError as exc:
        raise DirectUnavailable(str(exc)) from exc
    except transport.FatalTransportError as exc:
        raise FatalTransportError(str(exc)) from exc
    if handle.mode != 'direct':
        reason = handle.mode_reason
        if handle.close() != COMPLETED:
            raise FatalTransportError(state.restart_required or 'direct draw fallback could not be released')
        raise DirectUnavailable(reason)
    session = DirectSession(handle, solver, DirectRenderer(), sdk_fatal=transport.FatalTransportError,
                            sdk_reason=lambda: state.restart_required, window=window)
    session.attach()
    return session
