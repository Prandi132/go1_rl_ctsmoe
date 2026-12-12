# Go1 assets

Run `./go1_rl_moects.sh --fetch-go1-assets` to fetch the NVIDIA USD layers and legacy actuator weights during local setup.

- `usd/go1.usd` and `usd/Props/instanceable_meshes.usd` come from `Isaac/IsaacLab/Robots/Unitree/Go1` in the Isaac Sim 6.2 asset collection. Keep the `Props` directory next to `go1.usd` so the USD reference resolves. `OmniPBR.mdl` is a renderer-provided MDL module.
- `actuators/unitree_go1.pt` comes from `Isaac/IsaacLab/ActuatorNets/Unitree` in the same collection. Isaac Lab's Go1 actuator configuration credits [Walk These Ways](https://github.com/Improbable-AI/walk-these-ways) for the MLP.
- `urdf/go1.urdf` was derived from the Go1 MuJoCo model in `locomotion/deploy/assets/go1/go1.xml` in the workspace. It reuses that model's STL meshes and inertias, represents each collision capsule as a cylinder and two spheres, and uses joint effort and speed limits from Isaac Lab's Go1 configuration. The copied mesh license is in `urdf/LICENSE`.

Isaac Lab training loads the USD and uses delayed position PD. MuJoCo also uses position PD by default. The MLP weights support playback of older Go1 policies. The URDF provides a separate reference for inspecting or importing the robot.
