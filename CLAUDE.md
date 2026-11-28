# ObstacleDistill

Pseudo-label knowledge transfer from Grounding DINO (teacher) to YOLO11n (student) for nighttime obstacle detection on BDD100K (classes: car, pedestrian, cyclist=BDD "rider").

- Live project status, decisions and open items: docs/STATUS.md (kept up to date by the session building the project).
- Env: `uv sync`, Python 3.12, `uv run pytest -q`. GPU runs happen on Colab.
- Never invent experimental results; numbers only come from files in results/ produced by actual runs.
- No comments in code. Commits are authored by the user only, no Claude co-author trailer; don't push without the user's go-ahead.
