# ST Renderer

Standalone StreetWorld renderer for trained Street Gaussian scenes. It has no
EasyDrive import and exposes the interface StreetWorld already uses:

```python
from st_renderer import SimulatorInterface

renderer = SimulatorInterface("nuscenes")
renderer.load_metadata(scene_name)
renderer.load_model(scene_name)
renderer.update_scene(timestamp, object_poses)
images = renderer.render(K, heights, widths, extrinsics)
renderer.close()
```

`K` is `[B, 3, 3]`, `extrinsics` is `[B, 4, 4]`, and `heights`/`widths` are
Python lists. `render()` returns uint8 RGB `[B, H, W, 3]`.

Fast Gauss initializes OpenGL on the first render. Run all rendering and
`close()` on the same thread; importing the renderer does not create an OpenGL
context. Reuse that thread across scene resets so the context and render buffers
can be reused. `close()` releases Fast Gauss resources and its owned EGL context.

`scene_name` is a four-digit NuScenes name or a Waymo name such as
`001-segment-1422926405879888210`. Scene metadata and model data are loaded
from one NPZ archive under the dataset root. NuScenes vector maps are loaded
from `map_cache.npz` under the same root.

Place each OBJ in `ground/<scene_name>.obj` next to the scene archives.
`load_metadata()` returns the OBJ path as its fifth value. NuScenes scenes
without a mesh use a plane. Waymo and an explicit `ground_dir` require an OBJ
for every requested scene.

Runtime requirements outside this repository are the local `fast_gauss`,
`mixplat`, and `nvdiffrast` CUDA packages; `trajdata` is only used for
NuScenes maps.

### Appearance

Background SH degree (0–3) is inferred from the PLY coefficient count.
Object features use the spatial and temporal layout stored in the checkpoint.

PPISP is off by default. To use the trained controller, make the training
environment's `ppisp` package and matching `ppisp_cuda` extension importable,
and load an archive with a `ppisp` member:

```python
renderer = SimulatorInterface("nuscenes", use_ppisp=True)
```

The controller runs on floating-point RGB after sky compositing and before
8-bit conversion. It uses `frame_idx=-1` for simulated views. The full rig
defaults to the camera order returned by `load_metadata()`. For a subset or
a different order, pass the corresponding `camera_names` to `render()`.
Keep the same camera rig and intrinsics while a scene is loaded.
