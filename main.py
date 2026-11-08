"""
Step 1 — Check the environment and access to the Fashion-MNIST dataset.

First checks that the VSC modules needed by this lab are loaded. The names
below are the ones listed in the KU Leuven OnDemand module browser (wice and
mindwell, 2025a toolchain):

    module load cluster/wice/interactive
    module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
    module load matplotlib/3.10.3-gfbf-2025a
    module load Seaborn/0.13.2-gfbf-2025a
    module load tqdm/4.67.1-GCCcore-14.2.0
    module load Pillow/11.3.0-GCCcore-14.2.0
    python -m pip install --user scikit-learn

scikit-learn is imported in steps 03, 04 and 16, but Leuven has no 2025a
build (only 1.5.2-gfbf-2024a, which uses a different Python). After the
modules load, this script therefore checks `import sklearn` and, if it
fails, prints a `pip install --user` line. Do not `module load` the 2024a
scikit-learn next to the 2025a PyTorch bundle.

Then checks that the dataset folder (FASHION_MNIST_PATH in common.py) exists
and is readable, and lists its contents. Nothing is downloaded.

Output: printed summary only (no files written)
Next step: 02_explore_data.py
"""

import os
import sys

# Exact strings from $LOADEDMODULES / `module list` on wice and mindwell.
REQUIRED_MODULES = [
    "PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl",  # torch, numpy
    "matplotlib/3.10.3-gfbf-2025a",                     # plots (02, 08–17)
    "Seaborn/0.13.2-gfbf-2025a",                        # confusion-matrix heatmap (16)
    "tqdm/4.67.1-GCCcore-14.2.0",                       # progress bar in common.py
    "Pillow/11.3.0-GCCcore-14.2.0",                     # matplotlib needs this to write PNGs
]


def check_modules_loaded() -> bool:
    """Check that the required modules are loaded (Lmod lists them in $LOADEDMODULES)."""
    loaded = [m for m in os.environ.get("LOADEDMODULES", "").split(":") if m]
    missing = [m for m in REQUIRED_MODULES if m not in loaded]

    if missing:
        print("Error: required module(s) not loaded:")
        for m in missing:
            print(f" - {m}")
        print("\nLoad the full set (copy-paste):")
        print("    module load cluster/wice/interactive")
        for m in REQUIRED_MODULES:
            print(f"    module load {m}")
        return False

    print("OK: Required modules loaded:")
    for m in REQUIRED_MODULES:
        print(f" - {m}")
    print()
    return True


def check_sklearn() -> bool:
    """sklearn has no 2025a module on Leuven; it may still be importable from the bundle."""
    try:
        import sklearn  # noqa: F401
    except ImportError:
        print("Error: Python package scikit-learn is not importable.")
        print("Leuven has no scikit-learn build on the 2025a toolchain (needed by")
        print("steps 03, 04 and 16). Install it into your user site, then re-run:")
        print()
        print("    python -m pip install --user scikit-learn")
        print()
        return False
    print("OK: scikit-learn is importable\n")
    return True


def check_dataset_access(dataset_path):
    if not dataset_path.exists():
        print(f"Error: Path '{dataset_path}' does not exist.")
        return

    can_read = os.access(dataset_path, os.R_OK | os.X_OK)
    can_write = os.access(dataset_path, os.W_OK)

    if can_read:
        mode_str = "Read-Write" if can_write else "Read-Only"
        print(f"OK: Access granted ({mode_str} access)\n")

        print("Files and directories in dataset:")
        for item in dataset_path.iterdir():
            print(f" - {item.name}")
    else:
        print(f"Error: Permission denied for '{dataset_path}'.")


def main():
    if not check_modules_loaded():
        sys.exit(1)

    # Imported only after the module check: common.py needs numpy/torch,
    # which are only available once the modules are loaded.
    from common import FASHION_MNIST_PATH

    if not check_sklearn():
        sys.exit(1)

    check_dataset_access(FASHION_MNIST_PATH)


if __name__ == "__main__":
    main()
