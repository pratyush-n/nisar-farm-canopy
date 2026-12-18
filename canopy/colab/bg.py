import os
import subprocess


def bg(script, *args):
    """Start a script on the Colab machine that keeps running after this call; logs to script_args.log."""
    name = "_".join([script, *map(str, args)])
    subprocess.Popen(["python3", "-u", script, *map(str, args)], cwd="/content/w", stdout=open(f"/content/w/{name}.log", "w"), stderr=subprocess.STDOUT,
                     env={**os.environ, "NISAR_ENV": "/content/w/login.env", "NISAR_JAR": "/content/w/jar.bin", "OMP_NUM_THREADS": "2"}, start_new_session=True)
    print("started", name)
