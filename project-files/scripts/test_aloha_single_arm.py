"""Check a single ALOHA arm can move while the other remains near its reset pose."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from environments.aloha_single_arm import SingleArmAlohaProbe


def main():
    env = SingleArmAlohaProbe(arm="right")
    try:
        start, info = env.reset(seed=42)
        assert start.shape == (31,) and np.isfinite(start).all()
        print("Observation shape:", start.shape)
        print("Cube XYZ:", np.round(start[-3:], 4))
        print("Initial left arm qpos:", np.round(start[:6], 4))
        print("Initial right arm qpos:", np.round(start[7:13], 4))

        # A small right-waist target offset, keeping the left arm at its reset pose.
        command = np.zeros(7, dtype=np.float32)
        command[0] = 1.0
        command[6] = 1.0  # right gripper open
        end = start
        for step in range(20):
            end, _, terminated, truncated, _ = env.step(command)
            assert np.isfinite(end).all(), "Non-finite state encountered"
            if terminated or truncated:
                raise RuntimeError(f"Upstream transfer episode ended at step {step}")

        right_shift = float(np.linalg.norm(end[7:13] - start[7:13]))
        left_shift = float(np.linalg.norm(end[:6] - start[:6]))
        print("Right-arm joint displacement norm:", f"{right_shift:.6f}")
        print("Left-arm joint displacement norm:", f"{left_shift:.6f}")
        print("Final cube XYZ:", np.round(end[-3:], 4))
        if right_shift < 0.005:
            raise AssertionError("Right arm did not measurably move. Inspect target mapping.")
        if left_shift > 0.05:
            raise AssertionError("Inactive left arm moved unexpectedly; inspect control targets.")
        print("PASS: Single-arm control and state extraction probe")
        print("NOTE: This does NOT test two-block stacking or RL.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
