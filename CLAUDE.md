# my_trace

Cat-ear girl pencil-animation pipeline. Design: `docs/superpowers/specs/2026-12-05-cat-girl-animation-pipeline-design.md`.

## Local tools
- Blender 5.3.0: `E:\Program Files\Blender Foundation\Blender 5.3\blender.exe` (also `BLENDER` in `.env`). Run headless: `blender.exe --background --python <script>`.
- Blender MCP (Blender Lab, source `E:\blenderMCP\blender_mcp`): project `.mcp.json` server `blender` (via `uvx`), talks to Blender on `localhost:9876`. Add-on installed at `%APPDATA%\Blender Foundation\Blender\5.3\extensions\user_default\mcp`. Start a headless Blender for it with:
  `blender.exe --background --online-mode --addons bl_ext.user_default.mcp --command blender_mcp` (or enable "MCP" + Auto-start in Blender's Add-on preferences for the GUI). Use MCP for interactive rig inspection and API docs; production rig/pose work stays in scripted headless runs under `rig/`.
- Python deps via `uv` (e.g. `uv run --with av --with pillow ...`); no local torch.

## GPU / Slurm
- Training and generation run on a Slurm cluster (L40S 48 GB). User syncs the repo and runs `sbatch`; never set `--account`.
- Run `module load cuda` (lowercase on this cluster) before any GPU use, including inside each GPU job script.
- Every job: wall time ≤ ~3 h (split long work into chained/array jobs with checkpoint resume), and `--mail-type=END,FAIL --mail-user=$EMAIL` with `EMAIL` from `.env`.
- Budget: ≤ ~15 GPU-hours per finished video.

## Reviews
- User approves the sample-sufficiency gate after the first training run and every finished video (contact sheet + mp4).

## Git
- Commit permission: granted by user (2026-12-05) — commit and push without asking. Remote: `origin` → github.com/BedrockMark/my-trace (main tracks origin/main).
- Not versioned: `reference/` (source videos), `data/drawings/`, `data/faces/` (regenerable images).
