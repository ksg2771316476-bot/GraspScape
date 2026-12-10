# Libraries and asset sources

Runtime libraries are installed separately through `requirements.txt`: NumPy, SciPy, Trimesh, MuJoCo, Viser and Pillow. Their licenses remain with their distributions.

## Gripper references

Simplified collision URDFs are included in `assets/grippers/`.

- **Franka Hand:** travel and pad dimensions are based on the [official Xacro](https://raw.githubusercontent.com/frankarobotics/franka_ros/develop/franka_description/robots/common/franka_hand.xacro).
- **Robotiq 2F-85:** the maximum opening follows the [manufacturer's simulation guide](https://github.com/robotiq/isaacsim_assets/blob/main/grippers/GRIPPER_SIMULATION_GUIDE.md). This project uses a parallel-jaw approximation and does not reproduce the four-bar linkage.
- **Weiss WSG 50:** finger travel follows the [manufacturer's manual](https://weiss-robotics.com/servo-electric/wsg-series/product/wsg/?cid=11014&file=files%2Fdownloads%2Fwsg%2Fum_wsg50_en.pdf), with example narrow fingers.
- **AgileX PiPER:** each finger travels 35 mm. Collision envelopes are simplified from measurements of the [original URDF and meshes](https://github.com/agilexrobotics/piper_ros/blob/noetic/src/piper_description/urdf/piper_description.urdf).

The housings and other collision dimensions are simplified envelopes, not exact manufacturer CAD models. Gripping force is controlled by the application's **Grip force** setting.

## Scene assets

Room models, household objects and their labels are included in the project. Wood, parquet, stone, fabric and window-view textures use locally stored Poly Haven assets; loading these textures does not require visiting the asset website.

- [Wood Table 001](https://polyhaven.com/a/wood_table_001)
- [Herringbone Parquet](https://polyhaven.com/a/herringbone_parquet)
- [Marble 01](https://polyhaven.com/a/marble_01)
- [Fabric Pattern 07](https://polyhaven.com/a/fabric_pattern_07)
- [Venice Sunset](https://polyhaven.com/a/venice_sunset)
- [Poly Haven asset license](https://polyhaven.com/license)
