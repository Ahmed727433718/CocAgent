"""
Permanent Memory Export & GitHub Auto-Sync Module (/export & /save).
Bundles only lightweight high-value memory:
  - checkpoints/agent_best.pt (trained neural brain)
  - data/user_armies.json (user's exact custom army, heroes, equipment, pets)
  - pro_replays/*.json (extracted pro replay & PDF curriculum summaries — skips heavy .mp4 files!)
"""
import os
import glob
import zipfile
import subprocess
from typing import Tuple


def export_memory_zip(bot_root: str, out_zip_path: str) -> Tuple[str, int, float]:
    """Create a compact bot_memory.zip containing trained weights, custom army, and replay summaries."""
    files_added = 0
    with zipfile.ZipFile(out_zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        candidates = [
            os.path.join(bot_root, "checkpoints", "agent_best.pt"),
            os.path.join(bot_root, "data", "user_armies.json"),
        ]
        candidates.extend(glob.glob(os.path.join(bot_root, "pro_replays", "*.json")))

        for fp in candidates:
            if os.path.exists(fp) and os.path.isfile(fp):
                rel = os.path.relpath(fp, bot_root)
                zf.write(fp, arcname=rel)
                files_added += 1

    size_mb = os.path.getsize(out_zip_path) / (1024 * 1024) if os.path.exists(out_zip_path) else 0.0
    return out_zip_path, files_added, round(size_mb, 2)


def push_memory_to_github(repo_root: str, bot_subdir: str = "agent_bot") -> Tuple[bool, str]:
    """
    Force-add & push lightweight memory files to GitHub if GITHUB_TOKEN is configured.
    Returns (success, message).
    """
    gh_token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not gh_token:
        return False, "NO_TOKEN"

    bot_dir = os.path.join(repo_root, bot_subdir)
    targets = []
    for rel in [
        "checkpoints/agent_best.pt",
        "data/user_armies.json",
        "pro_replays/pdf_curriculum_summary.json",
    ]:
        if os.path.exists(os.path.join(bot_dir, rel)):
            targets.append(os.path.join(bot_subdir, rel))

    if not targets:
        return False, "لا توجد ملفات ذاكرة جديدة للحفظ بعد."

    try:
        subprocess.run(["git", "-C", repo_root, "config", "user.name", "SHAM-AGENT-Bot"], check=True)
        subprocess.run(["git", "-C", repo_root, "config", "user.email", "bot@cocagent.local"], check=True)
        subprocess.run(["git", "-C", repo_root, "add", "-f"] + targets, check=True)
        res_commit = subprocess.run(
            ["git", "-C", repo_root, "commit", "-m", "Auto-save SHAM AGENT trained memory & custom army"],
            capture_output=True, text=True
        )
        if "nothing to commit" in (res_commit.stdout + res_commit.stderr).lower():
            return True, "الذاكرة محدّثة بالفعل على GitHub ✅"

        remote_url = subprocess.check_output(["git", "-C", repo_root, "remote", "get-url", "origin"], text=True).strip()
        if remote_url.startswith("https://") and "@" not in remote_url:
            auth_url = remote_url.replace("https://", f"https://{gh_token}@", 1)
        else:
            auth_url = remote_url

        subprocess.run(["git", "-C", repo_root, "push", auth_url, "HEAD:main"], check=True, capture_output=True, text=True)
        return True, f"تم حفظ {len(targets)} ملفات ذاكرة مباشرة في GitHub للأبد ✅"
    except Exception as e:
        return False, f"تعذر الرفع المباشر لـ GitHub: {str(e)[:180]}"
