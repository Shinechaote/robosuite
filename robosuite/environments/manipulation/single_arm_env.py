import numpy as np

from robosuite.controllers.composite.composite_controller_factory import (
    is_part_controller_config,
    refactor_composite_controller_config,
)
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.grippers import PandaGripper
from robosuite.utils.transform_utils import mat2quat


class SingleArmEnv(ManipulationEnv):
    """
    Base class of the single-arm tasks with the API and dynamics of robosuite 1.4, which the robomimic and mimicgen
    datasets were recorded with.
    """

    def __init__(
        self, robots, controller_configs=None, mount_types=None, base_types="default", lite_physics=False, **kwargs
    ):
        if isinstance(controller_configs, dict) and is_part_controller_config(controller_configs):
            # 1.4 controller config: goals in the world frame, kept by actions without rotation
            controller_configs = {**controller_configs, "input_ref_frame": "world", "hold_ori_on_zero_delta": True}
            robot = robots if isinstance(robots, str) else robots[0]
            controller_configs = refactor_composite_controller_config(controller_configs, robot, ["right"])
        super().__init__(
            robots=robots,
            controller_configs=controller_configs,
            base_types=base_types if mount_types is None else mount_types,
            lite_physics=lite_physics,
            **kwargs,
        )

    def _load_model(self):
        super()._load_model()
        for gripper in self.robots[0].gripper.values():
            if isinstance(gripper, PandaGripper):
                gripper.speed = 0.01

    def _reset_internal(self):
        super()._reset_internal()
        # The memory layout of 1.4: it decides the rounding of the matrix products, which contacts amplify
        controller = self.robots[0].part_controllers["right"]
        for name in ("J_pos", "J_ori", "J_full"):
            if hasattr(controller, name):
                setattr(controller, name, np.asfortranarray(getattr(controller, name)))

    def _pre_action(self, action, policy_step=False):
        # 1.4 moves the gripper target every simulation step (by 0.01), 1.5 once per policy step (by 0.2)
        if not policy_step:
            controller = self.robots[0].composite_controller
            for part, gripper in controller.grippers.items():
                if isinstance(gripper, PandaGripper):
                    start, end = controller._action_split_indexes[part]
                    controller.part_controllers[part].set_goal(gripper.format_action(action[start:end]))
        super()._pre_action(action, policy_step)

    def _check_robot_configuration(self, robots):
        super()._check_robot_configuration(robots)
        if type(robots) is list:
            assert len(robots) == 1, "Error: Only one robot should be inputted for this task!"

    @property
    def _eef_xpos(self):
        return np.array(self.sim.data.site_xpos[self.robots[0].eef_site_id["right"]])

    @property
    def _eef_xmat(self):
        return np.array(self.sim.data.site_xmat[self.robots[0].eef_site_id["right"]]).reshape(3, 3)

    @property
    def _eef_xquat(self):
        return mat2quat(self._eef_xmat)
