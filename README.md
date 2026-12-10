# GraspScape

A local, browser-based tool for visualizing grasp difficulty on 3D objects. Inspect tested gripper poses, replay grasps, move objects, and compare physical settings in Bedroom, Kitchen and Workshop scenes.

## Features

- Surface heatmaps based on position and angle tolerance.
- Tested grasp poses with success, partial-hold and failure replay.
- Five parallel-gripper profiles and three interactive scenes.
- Local STL/OBJ import, object placement and adjustable mass distribution.

![GraspScape heatmap and pose inspection](docs/images/overview.jpg)

## Requirements

- Python 3.13 and an internet connection for installing the Python dependencies.
- A browser with WebGL support.
- A CPU for the grasp simulations. CUDA is not required.

The application and its calculations run on your own computer. Models, textures and practice objects are included. Validation was performed with Python 3.13 on Linux and macOS (Apple Silicon). Windows commands are included but have not been tested on Windows.

## Install and start

Clone the repository and enter its root directory:

```sh
git clone https://github.com/ksg2771316476-bot/GraspScape.git
cd GraspScape
```

Alternatively, use **Code > Download ZIP**, extract it, and open a terminal in the folder containing `app.py` and `requirements.txt`.

**macOS / Linux**

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py --open
```

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py --open
```

The browser opens at `http://127.0.0.1:8765`. If it does not open automatically, enter that address manually. Keep the terminal running while using the application; press Ctrl+C to stop it.

For subsequent launches, run only the last command for your platform. If port 8765 is occupied, append `--port 8781` and open `http://127.0.0.1:8781`.

## Quick start

1. Select a scene, object and gripper in the side panel. The first heatmap is calculated in the background; you can move objects while it loads.
2. Press **H** to inspect difficulty. Click a surface point, choose a tested pose, and select **Play grasp** or **Play failure** to see its result.
3. Press **G** for grasp interaction. Drag to move an object or right-drag to rotate it. **P** puts it down, **0** resets its orientation and **Esc** cancels the interaction.
4. Use **W/S/A/D** to move the camera. During manipulation, **Z/X** rolls the object and **R/F** changes its height.
5. Change mass, friction, grip force, center-of-mass shift or sampling density under **Analysis settings**, then recompute the heatmap.

### Import an object

Use **Import object**, choose the file units and select a local STL or OBJ. The model must be one closed, convex object: 1–300 mm in size, at most 20,000 triangles and at most 10 MB. Four practice STL files are included in `imports/grasp_practice/`. Imported objects can be moved, analyzed and removed through the interface.

### Read the heatmap

Green indicates greater tolerance to small position and angle errors; red indicates greater difficulty. Stable holds receive full credit, settled suspended partial holds receive half credit, and failures receive zero. Each point uses its best tested pose, with the weakest tested error direction controlling its score. Dark red means no tested pose held; it does not prove that every possible grasp is impossible.

## Source overview

| Files | Role |
| --- | --- |
| `app.py`, `pose_explorer.py` | Browser interface, controls and pose inspection |
| `geometry.py`, `grippers.py` | Mesh sampling, BVH queries, geometric checks and gripper profiles |
| `physics.py`, `replay.py`, `animation.py` | Contact simulation, symmetric grasp trials and collision-checked replay |
| `analysis.py`, `parallel_analysis.py`, `presets.py` | Candidate poses, error scoring, CPU workers and result caching |
| `heatmap.py` | Surface interpolation, colors and sample picking |
| `mass_distribution.py` | Center of mass and inertia |
| `placement.py`, `manipulation.py` | Object movement, release and settling |
| `workbench.py`, `interiors.py`, `room_objects.py`, `supplies.py` | Scenes and procedural objects |
| `assets/`, `imports/` | Textures, gripper URDFs and practice models |
| `test_*.py`, `demo_maps/` | Regression tests and reference-map fixtures |

Viser provides the browser visualization, MuJoCo solves contact dynamics, Trimesh processes meshes, NumPy/SciPy support numerical operations, and Pillow loads textures. Asset and gripper references are listed in `THIRD_PARTY.md`.

Verified heatmaps are stored locally under `.runtime/`. Repeated requests with matching geometry and settings reuse cached results. The first calculation takes longer and depends on object complexity, sample count and CPU performance.

## Tests

GitHub Actions runs the suite on Linux and macOS with Python 3.13. To run it locally, use the project folder:

```sh
# macOS / Linux
.venv/bin/python -m unittest discover -p 'test_*.py' -v
```

```powershell
# Windows PowerShell
.\.venv\Scripts\python.exe -m unittest discover -p "test_*.py" -v
```

All 57 regression tests passed in the clean macOS environment. Local browser startup, a complete 384-site heatmap, textures, gripper profiles and practice-model loading were also checked. The 13 maps in `demo_maps/` are reference fixtures, not the interface's final verified heatmaps. When platform-specific mesh calculations invalidate an old cache, tests verify archived candidate grasps locally instead of requiring that cache to load. The application always computes or loads its own validated results.

## Scope

Grippers use simplified collision geometry. Trials include a horizontal support and nearby workpieces, but not every furniture visual is a collision mesh. Manual movement is a placement tool, not robot-arm motion planning. Difficulty describes finite simulated trials rather than a real-world success probability.
