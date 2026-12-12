"""Isaac Lab articulation configuration for the Unitree Go1."""

from pathlib import Path

from isaaclab_assets.robots.unitree import UNITREE_GO1_CFG
from isaaclab_physx.sim.schemas import PhysxArticulationCfg
from locomotion_rl_lab.usd import TrainingUsdFileCfg

from .go1_actuator import GO1_ACTUATOR_CFG


GO1_BASE_LINK_NAME = "trunk"
GO1_USD_PATH = Path(__file__).resolve().parent / "usd" / "go1.usd"
GO1_CFG = UNITREE_GO1_CFG.replace(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=TrainingUsdFileCfg(
        usd_path=str(GO1_USD_PATH),
        activate_contact_sensors=True,
        rigid_props=UNITREE_GO1_CFG.spawn.rigid_props,
        articulation_props=[
            props.replace(solver_position_iteration_count=8, solver_velocity_iteration_count=4)
            if isinstance(props, PhysxArticulationCfg)
            else props
            for props in UNITREE_GO1_CFG.spawn.articulation_props
        ],
    ),
    actuators={"base_legs": GO1_ACTUATOR_CFG},
)
