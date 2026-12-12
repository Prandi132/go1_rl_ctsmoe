"""USD spawner for robot assets with optional visual branches."""

from collections.abc import Callable

import isaaclab.sim as sim_utils
from isaaclab.utils.configclass import configclass


def spawn_with_optional_visuals(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Deactivate visual geometry before cloning environments without rendering."""
    robot_prim = sim_utils.spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    if not cfg.visuals_enabled:
        from pxr import Usd

        stage = robot_prim.GetStage()
        visual_paths = [prim.GetPath() for prim in Usd.PrimRange(robot_prim) if prim.GetName() == "visuals"]
        for path in visual_paths:
            stage.GetPrimAtPath(path).SetActive(False)
    return robot_prim


@configclass
class TrainingUsdFileCfg(sim_utils.UsdFileCfg):
    """Allow headless training to omit visual-only geometry."""

    func: Callable | str = spawn_with_optional_visuals
    visuals_enabled: bool = True
