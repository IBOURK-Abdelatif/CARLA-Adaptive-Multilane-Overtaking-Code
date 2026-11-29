"""Reject unexpected files before a code-only release is published."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_ROOT_FILES = {"README.md", "LICENSE", "CITATION.cff", "requirements.txt", ".gitignore"}
ALLOWED_TOOLS = {"run_demo.py", "run_tests.py", "check_code_release.py"}
ALLOWED_CONFIGS = {"current_tactical_defaults.json", "current_controller_literals.json",
                   "current_weather_presets.json", "current_traffic_manager.json"}


def allowed(path):
    if len(path.parts) == 1:
        return path.name in ALLOWED_ROOT_FILES
    if path.parts[0] == "tools":
        return len(path.parts) == 2 and path.name in ALLOWED_TOOLS
    if path.parts[0] == "configs":
        return len(path.parts) == 2 and path.name in ALLOWED_CONFIGS
    if path.parts[:2] == ("routes", "town04"):
        return path.suffix in (".json", ".csv")
    if path.parts[0] == "src":
        return path.suffix in (".py", ".js", ".css", ".html") and path.name != "plot_article_results.py"
    return False


paths = [p.relative_to(ROOT) for p in ROOT.rglob("*") if p.is_file()
         and ".git" not in p.parts and "__pycache__" not in p.parts]
unexpected = [str(p) for p in paths if not allowed(p)]
if (ROOT / ".git").exists():
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=str(ROOT)).decode().split("\0")
    unexpected += [p for p in tracked if p and not allowed(Path(p))]
if unexpected:
    raise SystemExit("Unexpected release files:\n" + "\n".join(sorted(set(unexpected))))
print("Code-release allowlist passed: {} files; no historical result directories or figures.".format(len(paths)))
