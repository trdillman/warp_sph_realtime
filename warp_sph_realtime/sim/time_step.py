"""A time step that follows the fluid's speed (Adaptive Time Step).

A pressure wave crosses h in h / c seconds, and moving fluid carries it further, so the step that stays stable is a
fraction of h / (c + v) for the fastest thing in the scene, v. The fixed step, 0.4 h / c, has to leave room for the
hardest impact all the time. This one takes 0.7 h / (c + v): longer than the fixed step while the fluid is slower than
0.75 c, shorter during impacts beyond that. The fluid's stiffness is unchanged.

The speed is measured on the GPU after every solver call and read one call later, so the CPU never waits for work it
has just queued. The step depends only on the simulation's own past, so a replay takes the same steps.
"""

import math
from collections import deque

import warp as wp

GAIN = 1.75       # largest step relative to the fixed one: cfl_factor 0.4 becomes 0.7
PER_OCTAVE = 8    # steps come in sizes 2^(1/8) apart, so a few captured CUDA graphs serve a whole run
SMALLEST = 24     # at most 2^(24/8) = 8 times below the largest


@wp.kernel(enable_backward=False)
def k_fastest(vel: wp.array[wp.vec3], out: wp.array[float]):
    v = wp.length(vel[wp.tid()])
    if v > out[0]:  # the value only grows, so a stale read costs one atomic, never a wrong result
        wp.atomic_max(out, 0, v)


@wp.kernel(enable_backward=False)
def k_fastest_collider(lin: wp.array[wp.vec3], ang: wp.array[wp.vec3], lower: wp.array[wp.vec3],
                       upper: wp.array[wp.vec3], out: wp.array[float]):
    c = wp.tid()
    reach = wp.length(wp.max(wp.abs(lower[c]), wp.abs(upper[c])))  # farthest point from the pivot, or beyond
    wp.atomic_max(out, 0, wp.length(lin[c]) + wp.length(ang[c]) * reach)


def step_size(largest: float, sound_speed: float, speed: float) -> float:
    """The largest allowed step size for this speed; the smallest one if the speed is not a number."""
    if not math.isfinite(speed):
        level = SMALLEST
    else:
        level = min(math.ceil(PER_OCTAVE * math.log2(1.0 + speed / sound_speed) - 1e-9), SMALLEST)
    return largest * 2.0 ** (-level / PER_OCTAVE)


class SpeedFollower:
    """Chooses a solver's next time step. Owned by RealtimeWCSPHSolver while its step is adaptive."""

    def __init__(self, device, fixed_dt: float):
        self.device = wp.get_device(device)
        self.fixed_dt = fixed_dt
        self.longest_call = math.inf  # seconds one solver call may cover (the viewport's frame)
        self.graphs: dict[tuple[int, float], object] = {}  # (address of the positions, step) -> captured graph
        self._free = [(wp.zeros(1, dtype=float, device=self.device),
                       wp.zeros(1, dtype=float, device="cpu", pinned=self.device.is_cuda)) for _ in range(2)]
        self._measuring: deque = deque()

    def next_step(self, solver) -> float:
        """Call after a solver call: measures its result and returns the step for the next one."""
        self._measure(solver)
        if len(self._measuring) < 2:
            return self.fixed_dt
        slot, event = self._measuring.popleft()
        if event is not None:
            wp.synchronize_event(event)
        self._free.append(slot)
        return self._limited(solver, float(slot[1].numpy()[0]))

    def _limited(self, solver, speed: float) -> float:
        sound_speed = (7.0 * solver.stiffness / solver.rest_density) ** 0.5
        largest = GAIN * solver.cfl_factor * solver.h / sound_speed
        if solver.max_dt is not None:
            largest = min(largest, solver.max_dt)
        # A longer step would lower the cap on a thick fluid's viscosity: grow only up to where it starts to bind.
        largest = min(largest, max(self.fixed_dt, solver.longest_viscous_step))
        if solver.nozzles_need_fixed_step and not solver.emission_exhausted:
            largest = min(largest, self.fixed_dt)  # a new particle must not start inside a wall's boundary layer
        return self.within_call(step_size(largest, sound_speed, speed), solver.substeps)

    def within_call(self, dt: float, substeps: int) -> float:
        """`dt` shortened so that a call stays within `longest_call`; the fixed step is never shortened."""
        return min(dt, max(self.fixed_dt, 0.999 * self.longest_call / substeps))

    def _measure(self, solver):
        slot = self._free.pop()
        fastest, host = slot
        fastest.zero_()
        if solver.active_count:
            wp.launch(k_fastest, dim=solver.active_count, inputs=[solver.vel, fastest], device=self.device)
        if solver.has_emitters and not solver.emission_exhausted:
            wp.launch(k_fastest, dim=len(solver.nozzle_vel), inputs=[solver.nozzle_vel, fastest], device=self.device)
        if solver.animated_collider_names:
            wp.launch(k_fastest_collider, dim=solver.colliders.count, inputs=[
                solver.collider_lin, solver.collider_ang, solver.colliders.lower, solver.colliders.upper, fastest],
                device=self.device)
        wp.copy(host, fastest)
        event = wp.get_stream(self.device).record_event() if self.device.is_cuda else None
        self._measuring.append((slot, event))
