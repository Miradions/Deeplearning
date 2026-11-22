
import subprocess


def sbatch(script, *, dependency=None, array=None,
           exports=None):
    cmd = ["sbatch", "--parsable"]

    if dependency:
        cmd.append(f"--dependency={dependency}")

    if array:
        cmd.append(f"--array={array}")

    if exports:
        cmd.append("--export=ALL," + ",".join(
            f"{key}={value}"
            for key, value in exports.items()
        ))

    cmd.append(str(script))

    result = subprocess.run(
        cmd,
        check=True,
        capture_output=True,
        text=True,
    )

    # --parsable may include a cluster suffix.
    return result.stdout.strip().split(";")[0]
