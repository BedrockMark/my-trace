# Cat-ear girl rig

The Blender scene uses an FK armature and simple meshes for the body, oversized hoodie and sleeves, long hair, independently poseable cat ears, and a three-bone tail. The meshes make silhouette and intersections visible in Blender. The Wan inputs use the projected joints and Plan 1 pencil drawings.

## Export a shot

Set `BLENDER` in the project `.env` or pass `--blender` with the executable path. The dataset needs the Plan 1 `manifest.jsonl`, `drawings/`, and `faces/`. To restore missing face crops from prepared drawings, run `uv run python -m pipeline.prep.faces`.

```powershell
uv run python -m pipeline.pose.shot --pose wave --expression neutral --out outputs/demo/wave
```

| Preset | Action |
| --- | --- |
| `lie_flat` | Lying prone, viewed from three quarters |
| `get_up` | Prone to crouch to standing, with a camera move |
| `sit` | Seated with bent knees |
| `stand` | Neutral standing |
| `wave` | Wave with the right paw |
| `paws_up` | Bring both paws to the chest |
| `jump` | Crouch, take off, and land |
| `startle` | Flinch with ear, hair, and tail motion |
| `close_up` | Head turn and push-in |

`--frames` defaults to 33 and accepts counts of the form 4N+1 starting at 5. `--fps` defaults to 16. `--size` sets the square Wan pose video canvas and must be a positive multiple of 16. The default is 960. Every export uses a new output directory.

By default, the reference is `40931624627/0017`, a reviewed full-body front drawing. `--reference-id` selects another reviewed training drawing. Set `--expression` to an expression label from the manifest, or also supply `--face-id` to use a specific matching crop. The selected 512×512 expression crop holds for that shot. Cut to a different shot to change expressions.

| File | Contents |
| --- | --- |
| `src_pose.mp4` | RGB pose frames on black rendered with the vendored Wan line renderer, encoded as H.264 |
| `src_face.mp4` | Synchronized 512×512 expression crop video |
| `src_ref.png` | Canonical or selected training drawing |
| `motion.json` | Frame times, camera transforms and projection matrices, body-20 and extended points, velocities, and the selected dataset IDs |

Feed the output directory to Wan2.2-Animate as `--src_root_path`. The rig is fitted to the character already, so the exporter writes its projections directly. [Wan2.2-Animate source loader](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/animate.py#L247-L259)

The motion file uses 1080×1080 top-left pixel coordinates. Each point is `[x, y, confidence]`. Confidence is zero past the frame or camera clip planes, and for facial landmarks facing away from the camera. Body pose confidence otherwise represents visibility in the camera bounds. Limbs obscured by the hoodie or body still provide their inferred rig position. Velocities use `[vx, vy]` in screen pixels per second and include camera motion. The first visible sample starts at zero. Velocity is null when a point is hidden in either of the two frames used to measure it. Camera matrices are row-major Blender matrices.

## Script a shot

Save a trusted Blender Python script that defines `animate(rig, scene, frames)`. This example turns the camera toward the character's left while she holds the paws-up pose.

```python
from rig.pose_library import PAWS, key_camera, key_pose


def animate(rig, scene, frames):
    key_pose(rig, scene, 1, PAWS)
    key_camera(scene, 1)
    key_camera(scene, (frames + 1) // 2, position=(3.5, -4.8, 1.4))
    key_camera(scene, frames, position=(5.9, -1.1, 1.55))
```

```powershell
uv run python -m pipeline.pose.shot --shot-script turn.py --expression shocked --out outputs/demo/turn
```

The rig faces −Y and anatomical left is +X. `key_pose` takes bone-name keys and Euler angles in degrees about each bone's unposed world axes. It keys FK rotations and places the lowest proxy on the floor before applying the optional world-space offset. You can also key Blender bones and cameras directly. See `pose_library.py` for timing, pose, and framing examples.

## Rebuild the Blender file

```powershell
uv run python -m rig.fit
$blender = 'E:\Program Files\Blender Foundation\Blender 5.3\blender.exe'
& $blender --background --factory-startup --python-exit-code 1 --python rig/build.py
```

`proportions.json` records the six reviewed standing skeletons used for the fit. Each trace is centered at the hips and normalized by its ear-to-toe span. The fit takes the median position and symmetrizes paired landmarks. The mesh depth and tail root behind the pelvis are modeled in `build.py` because the traces provide front view measurements. The exported `tail_base` tracks where the tail emerges from behind the body, as marked in the traces.
