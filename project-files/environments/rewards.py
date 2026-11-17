"""Staged reward for the stacking task: reach -> grasp -> lift -> align -> stable.

Design rules (each one answers a failure mode we would otherwise have to explain):

* **Memoryless.** The reward depends only on the current physical state, never on
  what happened earlier in the episode. No latched bonuses, so nothing can be
  collected twice by undoing and redoing a step.
* **Staged.** Every stage is worth more per step than the best the previous
  stage can pay. Holding a lifted cube forever is always worse than stacking it.
* **A cost, not an income.** The per-step reward is ``score / max_score - 1``,
  which lies in [-1, 0]. Success ends the episode at reward 0, so finishing
  sooner is always better and the agent never gains by postponing success to
  keep collecting shaping reward.
* **Five named terms, logged separately.** ``reach``, ``grasp``, ``lift``,
  ``align`` and ``stable`` are each in [0, 1] and are returned individually so
  training curves show which term the agent is actually earning.

Stage scores for the ``stack`` task (``lift`` task: stages 0-1 only):

====== ============================== ================= ============
stage  condition                      score             range
====== ============================== ================= ============
0      cube not grasped               reach - open pen. [0, 1)
1      grasped, not yet lifted clear  2 + lift          [2, 3]
2      grasped and lifted clear       3 + align         [3, 4)
3      cube resting on target         4 + stable        [4, 5)
done   success held for the settle    max_score (6)
       interval
====== ============================== ================= ============
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

REWARD_TERMS = ('reach', 'grasp', 'lift', 'align', 'stable')
MAX_SCORE = {'lift': 4.0, 'stack': 6.0}
# Stage index reported once the task-specific success condition has been held.
SUCCESS_STAGE = {'lift': 2, 'stack': 4}


@dataclass(frozen=True)
class RewardState:
    """Physical quantities the reward is a function of (all measured, SI units)."""
    pinch_to_cube: float      # distance from pinch point to cube centre
    opening: float            # normalised gripper opening, 0 closed .. 1 open
    grasped: bool             # both finger pads touch the cube, cube between them
    height: float             # cube centre height above its resting height
    xy_error: float           # horizontal distance cube centre -> target centre
    z_above_goal: float       # cube centre height minus stacked-centre height
    on_target: bool           # supported by the target cube and within xy tolerance
    released: bool            # gripper open and no robot geom touching the cube
    flat: bool                # cube tilt within tolerance
    success: bool             # task success held for the settling interval
    tilt_deg: float = 0.0      # nearest-face tilt; used only by optional carry shaping


def staged_reward(task: str, s: RewardState, *, cube_edge: float, lift_success_height: float,
                  xy_tolerance: float, release_aperture: float, reach_scale: float,
                  align_scale: float, hover_clearance: float, hover_radius: float,
                  open_weight: float, carry_flatness_weight: float = 0.0,
                  carry_flatness_scale_deg: float = 20.0) -> tuple[dict, int, float]:
    """Return (terms, stage, score). ``score`` is on the scale of ``MAX_SCORE[task]``."""
    # --- five terms, each in [0, 1], computed regardless of the current stage ---------
    reach = 1.0 - np.tanh(reach_scale * s.pinch_to_cube)
    grasp = float(s.grasped)

    # Full lift credit once the cube bottom is above the target cube's top (stack) or
    # once it reaches the success height (lift task).
    lift_reference = cube_edge if task == 'stack' else lift_success_height
    lift = float(np.clip(s.height / lift_reference, 0.0, 1.0)) if s.grasped else 0.0
    lifted_clear = s.grasped and s.height >= lift_reference - 0.003

    # Path-aware placement distance: far from the target the cube should carry
    # ``hover_clearance`` above the stacked height, and only descend once it is over
    # the target. A plain straight-line distance would steer the cube into the side
    # of the target cube.
    excess = max(s.xy_error - xy_tolerance, 0.0)
    desired_z_above_goal = hover_clearance * min(excess / hover_radius, 1.0)
    place_distance = float(np.hypot(s.xy_error, s.z_above_goal - desired_z_above_goal))
    stacking = task == 'stack'      # the lift task has no target, so no align/stable
    align = (1.0 - np.tanh(align_scale * place_distance)) if stacking and lifted_clear else 0.0

    # Optional experiment: discount only within-stage lift/align credit smoothly.
    # Stage bases, transitions, physics and success criteria are unchanged.
    # Weight zero preserves the original reward exactly. At weight .5 the
    # discount never removes more than half the shaping credit, even at high tilt.
    if stacking and carry_flatness_weight:
        factor = 1.0 - carry_flatness_weight * (1.0 - np.exp(
            -(s.tilt_deg / carry_flatness_scale_deg) ** 2))
        lift *= factor
        align *= factor

    stable = 0.0
    if stacking and s.on_target:
        stable = (0.5 * float(np.clip(s.opening / release_aperture, 0.0, 1.0))
                  + 0.25 * float(s.released) + 0.25 * float(s.flat))

    terms = {'reach': float(reach), 'grasp': grasp, 'lift': lift,
             'align': float(align), 'stable': float(stable)}

    # --- staging ----------------------------------------------------------------------
    if s.success:
        return terms, SUCCESS_STAGE[task], MAX_SCORE[task]
    if stacking and s.on_target:
        return terms, 3, 4.0 + stable
    if stacking and lifted_clear:
        return terms, 2, 3.0 + align
    if s.grasped:
        return terms, 1, 2.0 + lift
    # Stage 0. A half-closed gripper is narrower than the cube and cannot descend
    # around it, so being closed while still away from the cube costs a little. The
    # penalty fades to zero at the cube centre, where closing is the right move.
    open_penalty = open_weight * (1.0 - s.opening) * min(s.pinch_to_cube / cube_edge, 1.0)
    return terms, 0, max(float(reach) - open_penalty, 0.0)
