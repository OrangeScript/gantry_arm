from moveit_configs_utils import MoveItConfigsBuilder
from moveit_configs_utils.launches import generate_move_group_launch


def generate_launch_description():
    moveit_config = MoveItConfigsBuilder("gantry_arm", package_name="gantry_arm_moveit_config").to_moveit_configs()
    existing_capabilities = moveit_config.move_group_capabilities.get("capabilities", "").strip()
    execute_capability = "move_group/ExecuteTaskSolutionCapability"
    if execute_capability not in existing_capabilities.split():
        moveit_config.move_group_capabilities["capabilities"] = (
            f"{existing_capabilities} {execute_capability}".strip()
        )
    return generate_move_group_launch(moveit_config)
