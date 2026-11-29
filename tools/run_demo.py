"""One current-snapshot CARLA demo; not a historical replay claim."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--route",default="town04_candidate_006_1000")
    p.add_argument("--profile",choices=("light","medium","dense"),default="light")
    p.add_argument("--weather",choices=("morning-clear","morning-foggy","morning-rainy","night-clear"),default="morning-clear")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--follow-only",action="store_true")
    p.add_argument("--dry-run",action="store_true")
    a=p.parse_args()
    command=[sys.executable,str(ROOT/"src/scripts/run_unified_physical_overtaking_demo.py"),
        "--map","/Game/Carla/Maps/Town04_Opt","--route-bank-root",str(ROOT/"routes/town04"),
        "--traffic-scene","legacy-nested","--legacy-nested-template","profile",
        "--legacy-nested-repeat-count","0","--legacy-nested-max-auto-repeat-count","4",
        "--legacy-nested-repeat-spacing-m","100","--maximum-overtake-lane-rank","0" if a.follow_only else "3",
        "--duration-seconds","160","--stop-at-route-end","--route-end-buffer-m","8",
        "--spectator-mode","follow","--ego-speed-mps","15","--ego-route-s-m","0",
        "--traffic-speed-scale","0.58","--print-every-seconds","1",
        "--output-root",str(ROOT/"artifacts/new_live_runs"),"--route-id",a.route,
        "--profile",a.profile,"--weather",a.weather,"--seed",str(a.seed)]
    print(subprocess.list2cmdline(command),flush=True)
    return 0 if a.dry_run else subprocess.call(command,cwd=ROOT)


if __name__=="__main__":raise SystemExit(main())
