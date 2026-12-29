"""The fence of the branch ``game``: the simulator, the controller and the tests of it stay those of ``main``.

    python tools/game_fence.py            compares with the last commit this branch took from origin/main

What the game needs from the simulator goes to ``main`` first, on its own and with its own tests."""
import subprocess
import sys

FENCED = ["src", "bench/local_house.py", "bench/houses.py", "bench/weather.py", "bench/devices.py", "bench/thermal_replay.py", "bench/replay.py", "bench/house_memory.py",
          "bench/run_pages.py", "bench/scenarios.py", "bench/what_if.py", "bench/real_house.py", "bench/battery_bench.py", "bench/run_boptest.py", "bench/boptest_env.py",
          "bench/boptest_mpc.py", "bench/boptest_data.py", "bench/data/days.json", "bench/data/nl_dayahead_weeks.json"]


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def main():
    base = git("merge-base", "origin/main", "HEAD")
    changed = git("diff", "--name-only", base, "--", *FENCED)
    print(f"compared with {base[:7]} of main: " + (f"changed inside the fence:\n{changed}" if changed else "the simulator is untouched"))
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
