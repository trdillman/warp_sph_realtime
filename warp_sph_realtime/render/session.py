"""Transport session owner (plan M4): one adapter, its positions scratch and its renderer.

The solver stays independent of transport: each tick it writes flat wp.vec3 positions into
the session scratch, which the adapter publishes. Selection follows the running backend:
Vulkan tries the exact-build interop adapter and OpenGL tries the GLInterop texture adapter;
each falls back once to labelled Readback on a recoverable failure, and a fatal error propagates
(the caller must stop and require restart). The caller chooses whether OpenGL comes through
here at all: the legacy VBO path (with its raw-GL SSFR) stays outside it. Session frames draw
SSFR through the gpu-module renderer (gpu_ssfr, P0.13).
This module is bpy-free; Blender-specific factories are imported lazily.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import Any

from .gpu_points import POINTS, SSFR, SURFACE
from .transport import COMPLETED, MAX_COUNT, FatalTransportError, RecoverableTransportError

VULKAN_LABEL = 'Vulkan interop (GPU copy, no CPU readback)'
GL_LABEL = 'OpenGL interop (GPU copy, no CPU readback)'
READBACK_LABEL = 'Readback (CPU copy)'
HOLD = object()  # returned by a `produce` that goes on next tick: nothing to publish yet


class TransportSession:
    can_hold = True  # `positions` belongs to this session, so a batch of steps may span several ticks

    def __init__(self, transport, positions, renderer, backend: str, reason: str = '', count: int | None = None,
                 retryable: bool = False, copies: int = 1, room: int = 0, carried: Any = None, speeds: Any = None):
        self.transport = transport
        self.count = count  # simulated particles; a solver of the same size can reuse the session
        self.copies = copies  # drawn particles per simulated one; the transport carries count * copies
        self.room = room  # how many entries it carries when it has room for a surface mesh too, else 0
        self._carried: Any = carried  # positions and speeds of the copies, or a mesh
        if carried is None and (copies > 1 or room):
            self._carried = _carrier(room or copies * (count or 0))
        self._published = -1  # number of the newest published frame, as the transports count them
        self._meshes: dict[int, int] = {}  # published frames that hold a surface mesh -> faces to draw
        self.positions = positions
        self.speeds = speeds  # else allocated by the first tick that carries speeds
        self.renderer = renderer
        self.backend = backend
        self.reason = reason
        self.retryable = retryable
        self.waits = 0
        self.close_result = ''
        self._redrawn = -1

    @property
    def label(self) -> str:
        if not self.transport.capabilities().zero_copy:
            return READBACK_LABEL
        return GL_LABEL if self.backend == 'OPENGL' else VULKAN_LABEL

    @property
    def fatal_reason(self) -> str:
        return self.transport.fatal_reason

    def tick(self, produce: Callable[[Any], Any], speeds: Callable[[Any], None] | None = None,
             split: Callable[..., None] | None = None, surface: Callable[..., int] | None = None) -> bool:
        """Timer: skip (never block) while the adapter has no slot; else produce and, unless it returned HOLD, publish.

        ``speeds`` writes one speed per particle of the state ``produce`` left behind; it costs no extra
        transfer (see the transports' ``publish``). ``split`` turns positions and speeds into the drawn
        particles when there are several per simulated one. ``surface`` turns the positions into a mesh, which is
        published in their place, and returns how many faces to draw."""
        if not self.transport.can_publish():
            self.waits += 1
            return False
        try:
            if produce(self.positions) is HOLD:
                return True
            if speeds is not None:
                if self.speeds is None:
                    self.speeds = _device_values(self.count)
                speeds(self.speeds)
            positions, values, faces = self.positions, None if speeds is None else self.speeds, None
            if self.copies > 1 or self.room:
                assert split is not None and speeds is not None
                drawn = self.copies * (self.count or 0)
                if surface is not None and self.room:
                    faces = surface(positions, *self._carried)
                else:  # one copy is the particle itself
                    split(positions, values, *(a[:drawn] for a in self._carried) if self.room else self._carried)
                positions, values = self._carried
        except Exception as exc:  # Warp surfaces sticky CUDA errors as plain exceptions
            raise FatalTransportError(f'solver step failed; CUDA state unknown: {exc}') from exc
        if not self.transport.publish(positions, values):
            return False
        self._published += 1
        self._meshes.pop(self._published - 8, None)  # older than any frame a transport can still show
        if faces is not None:
            self._meshes[self._published] = faces
        return True

    @property
    def shows_mesh(self) -> bool:
        """Whether the newest published frame holds a surface mesh."""
        return self._published in self._meshes

    def take_new_frame(self) -> bool:
        """Timer: True once per newly drawable frame. Redrawing only then keeps the viewport
        from contending with the solver on ticks that skipped or are still producing."""
        frame = self.transport.newest_frame()
        if frame <= self._redrawn:
            return False
        self._redrawn = frame
        return True

    def draw(self, settings) -> bool:
        """Viewport draw: the adapter rejects foreign windows/contexts and draws nothing."""
        frame = self.transport.positions_texture()
        if frame is not None:  # shown by Blender's own redraw: no extra redraw for it
            self._redrawn = max(self._redrawn, frame.frame)
            if frame.frame in self._meshes:
                return self.renderer.draw(replace(frame, count=self._meshes[frame.frame]),
                                          replace(settings, mode=SURFACE))
            if self.room:
                frame = replace(frame, count=self.copies * (self.count or 0))
                if settings.mode == SURFACE:  # the mesh comes with the next frame
                    settings = replace(settings, mode=SSFR)
        if self.copies > 1:  # the copies share their particle's volume; a point stays at least one pixel
            size = settings.size * self.copies ** (-1.0 / 3.0)
            settings = replace(settings, size=max(size, 1.0) if settings.mode == POINTS else size)
        return self.renderer.draw(frame, settings)

    def close(self) -> str:
        """Idempotent; the transport result is authoritative (completed/quarantined/failed)."""
        if not self.close_result:
            self.close_result = self.transport.close()
            self.renderer.free()
            if self.close_result == COMPLETED:
                self.positions = self.speeds = self._carried = None
        return self.close_result


def copies_that_fit(wanted: int, count: int) -> int:
    """The largest supported number of drawn particles per simulated one, up to ``wanted``, for ``count`` particles."""
    return max(c for c in (1, 4, 8) if c == 1 or (c <= wanted and c * count <= MAX_COUNT))


def surface_room(count: int) -> int:
    """Entries to reserve for the surface mesh of ``count`` particles (a 95,000 particle dam break needed 0.53 per
    particle, smaller ones need more)."""
    return min(2 * count + 65536, MAX_COUNT)


def _with_room(create, count: int, copies: int, surface: bool, release_surface=None) -> tuple:
    """An adapter for every copy and the surface mesh, or for the simulated particles alone when that fails (GPU
    memory). Returns it with the copies and the room it has, and the arrays that fill it (None: the solver's own)."""
    room = max(count * copies, surface_room(count)) if surface and count else 0
    if copies > 1 or room:
        try:
            return _reserved(create, room or count * copies, count, copies, room)
        except RecoverableTransportError:
            pass
    if release_surface is not None:
        release_surface()
    return create(count), 1, 0, None, None


def _reserved(create, size: int, count: int, copies: int, room: int) -> tuple:
    """Reserve the arrays before the adapter opens and the solver runs, where running out of memory is recoverable."""
    try:
        carried, speeds = _carrier(size), _device_values(count)
    except (MemoryError, RuntimeError) as exc:
        if not out_of_memory(exc):
            raise FatalTransportError(f'split allocation failed; CUDA state unknown: {exc}') from exc
        raise RecoverableTransportError(f'the drawn particles need more memory: {exc}') from exc
    return create(size), copies, room, carried, speeds


def out_of_memory(exc: Exception) -> bool:
    """Whether an allocation was refused, which leaves CUDA usable. After any other CUDA error its state is unknown."""
    text = str(exc).lower()  # Warp's own message for a full GPU: "Failed to allocate N bytes on device ..."
    return isinstance(exc, MemoryError) or 'out of memory' in text or 'failed to allocate' in text


def _carrier(size: int) -> tuple:
    return _device_positions(size), _device_values(size)


def _device_positions(count: int):
    import warp as wp
    return wp.empty(count, dtype=wp.vec3, device='cuda:0')


def _device_values(count: int | None):
    import warp as wp
    return wp.empty(count or 0, dtype=float, device='cuda:0')


def open_session(backend: str, count: int, window: int, *, interop_unavailable: str = '', resolve=None,
                 create_vulkan=None, create_gl=None, create_readback=None, alloc=None,
                 renderer_factory=None, copies: int = 1, surface: bool = False,
                 release_surface=None) -> TransportSession:
    """Select and activate an adapter. Raises FatalTransportError (no fallback) or setup errors.

    A non-empty ``interop_unavailable`` (an earlier recoverable failure) skips interop:
    the fallback happens once per process, never as a per-session retry loop. ``copies`` draws that many
    particles per simulated one and ``surface`` makes room for a surface mesh, except through the CPU readback,
    where they would only cost time.
    """
    if resolve is None and backend == 'VULKAN':
        from .blender_symbols import resolve_current_blender as resolve
    if create_vulkan is None and backend == 'VULKAN':
        from .transport_vulkan import create
        create_vulkan = partial(create, allow_other_windows=True)  # e.g. Preferences may be open
    if create_gl is None and backend == 'OPENGL':
        from .transport_gl import create as create_gl
    if create_readback is None:
        from .transport import ReadbackTransport as create_readback
    if alloc is None:
        alloc = _device_positions
    if renderer_factory is None:
        from .gpu_ssfr import ViewportRenderer as renderer_factory

    transport, reason, retryable, room, carried, speeds = None, '', False, 0, None, None
    if backend == 'VULKAN' and interop_unavailable:
        reason = interop_unavailable
    elif backend == 'VULKAN':
        resolution = resolve()
        if resolution.available:
            try:
                transport, copies, room, carried, speeds = _with_room(
                    lambda n: create_vulkan(resolution.resolved, n, window=window), count, copies, surface,
                    release_surface)
            except RecoverableTransportError as exc:
                reason = f'Vulkan interop unavailable: {exc}'
                retryable = bool(getattr(exc, 'retryable', False))
        else:
            reason = f'Vulkan interop unavailable: {resolution.reason}' + \
                (f' ({resolution.detail})' if resolution.detail else '')
    elif backend == 'OPENGL' and interop_unavailable:
        reason = interop_unavailable
    elif backend == 'OPENGL':
        try:
            transport, copies, room, carried, speeds = _with_room(create_gl, count, copies, surface, release_surface)
        except RecoverableTransportError as exc:
            reason = f'OpenGL interop unavailable: {exc}'
            retryable = bool(getattr(exc, 'retryable', False))
    else:
        reason = f'no interop adapter for the {backend} backend'
    if transport is None:
        if release_surface is not None:
            release_surface()
        transport, copies = create_readback(count, reason=reason), 1
    try:
        return TransportSession(transport, alloc(count), renderer_factory(), backend, reason, count, retryable, copies,
                                room, carried, speeds)
    except BaseException:
        transport.close()
        raise
