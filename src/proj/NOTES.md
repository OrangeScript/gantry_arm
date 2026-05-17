# proj_task_executor Project Notes

## Session 1: Initial Setup & Legacy Components
- ROS 2 workspace at /root/ws_moveit uses colcon and Jazzy in this container.
- Packages: proj_interfaces (CartesianTaskPoint, CartesianTask, ExecuteCartesianTask messages), proj_task_executor
- Added ExecuteWeldPath.action for seam-point driven welding
- Added weld_action_server + clicked_point_weld_client for collision-aware torch reorientation
- space_weld_demo: segmented spatial welding (Cartesian segments + corner reorient)
- Initial proj package: chomp_global_waypoint_node with CHOMP-based planning

---

## Session 2: CHOMP Debugging Analysis & MTC Migration (2026-05-17)

### CHOMP Investigation (Reason for Abandonment)
Debugged "卡死" (stuck) issue - discovered 3-layer problem stack:

**Layer 1: Time stamp judgment too strict**
- MoveIt's getCurrentState rejected fresh joint_states due to timestamp semantics
- Fix: Added /joint_states heartbeat monitoring independent of MoveIt timestamps

**Layer 2: Callback blocking node's state reception**
- waypointsCallback executed long CHOMP planning directly, blocking /joint_states subscription
- Fix: Moved planning to background thread (detached std::thread)

**Layer 3: RobotState dirty transform queries**
- getGlobalLinkTransform() called on RobotState before update()
- Fix: Added explicit RobotState.update() before all transform queries

**Architectural Limitation:** Even after fixes, CHOMP approach suffered from single-segment blocking loops with no intermediate visibility. Decision: **Switch to Motion Task Constructor (MTC)**

### Why MTC Over CHOMP
- Native task tree transparency (each stage = clear planning decision)
- Stage-level solution filtering via Alternatives container
- RViz Motion Planning Tasks panel integration out-of-the-box
- Extensible architecture for future preprocessing/recovery stages

### New Implementation: mtc_linear_waypoint_node

**Location:** `src/proj/src/mtc_linear_waypoint_node.cpp` (~450 LOC)

**Task Architecture:**
1. CurrentState stage (generates current robot pose)
2. Per-waypoint Alternatives container (each waypoint: 6 roll-sampled MoveTo candidates)
3. MTC prunes infeasible branches automatically

**Core Methods:**
- `collapsePhysicalPoints()`: Deduplicate input points
- `referenceSegmentForPoint()`: Select orientation reference direction for each point
- `buildBaseOrientation()`: Quaternion aligned with segment vector (using rotation matrix + cross product)
- `sampleOrientationCandidates()`: Generate 6 roll-sampled candidates (every 60° around base)
- `createCartesianPlanner()`: Configure CartesianPath solver (min_fraction=0.98)
- `createPointAlternativesStage()`: Wrap one waypoint in Alternatives with MoveTo stages
- `createTask()`: Assemble full task tree
- `planTaskForWaypoints()`: Orchestrate init → plan(max_solutions) → publish → optional execute
- `waypointsCallback()`: Detach background thread, return immediately (non-blocking)

**Input/Output:**
- Input: /task_waypoints (geometry_msgs/PoseArray) — only positions extracted, orientations ignored
- Output: RViz Motion Planning Tasks panel via introspection.publishSolution()

**Parameters (launch defaults):**
- `num_roll_samples=6`, `stage_timeout_seconds=4.0`, `cartesian_min_fraction=0.98`, `auto_execute=false`

### Requirements Met ✓
- ✓ Auto-find feasible orientations per waypoint (roll-sampled candidates, Alternatives chooses feasible)
- ✓ Full path viability before execution (task.plan() only succeeds if entire chain feasible)
- ✓ All segments straight-line (CartesianPath solver, Cartesian-only constraints)
- ✓ Composable reusable methods (8 helper functions, single responsibility)
- ✓ Extensive inline comments explaining what and why
- ✓ RViz Motion Planning Tasks integration (auto_execute=false allows stepwise manual control)

### Build Configuration
- **CMakeLists.txt:** Added `moveit_task_constructor_core` find_package + ament_target_dependencies
- **package.xml:** Added `moveit_task_constructor_core` depend
- **Launch File:** `src/proj/launch/mtc_linear_waypoint.launch.py` (tuned defaults)
- **Build Result:** ✓ All targets compiled successfully, no errors

### Test Procedure
```bash
# Terminal 1: Launch gantry demo (TF, robot state, collision checking)
ros2 launch gantry_arm_moveit_config demo.launch.py

# Terminal 2: Launch MTC node
source install/setup.bash
ros2 launch proj mtc_linear_waypoint.launch.py

# Terminal 3: Publish test waypoints
ros2 topic pub --once /task_waypoints geometry_msgs/msg/PoseArray "
header: {frame_id: 'world'}
poses:
- position: {x: 0.80, y: 0.10, z: 0.60}
  orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}
- position: {x: 0.90, y: 0.15, z: 0.60}
  orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}
- position: {x: 1.00, y: 0.20, z: 0.62}
  orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}
"
```

**Expected Behavior:**
- Node logs: `Planning N waypoints` → `Task initialization...` → planning phases
- RViz Motion Planning Tasks panel shows task tree (CurrentState + per-waypoint stages)
- If successful: panel shows solution, allows step-by-step execution with "Execute Next" button

### Next Steps
1. Test MTC node against simulator/robot
2. Verify RViz Motion Planning Tasks panel displays task tree correctly
3. If working: implement execution service for automated stepwise control
4. Future: refactor input to pure points (no placeholder orientations), parameter tuning

### Build Command
```bash
source /opt/ros/*/setup.bash && cd /root/ws_moveit && colcon build --packages-select proj
```
