from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch_ros.parameter_descriptions import ParameterValue
import os
from ament_index_python.packages import get_package_share_directory

# Teleoperate the ORCA v2 hand (and the Franka arm) or the baby hand with the Rokoko glove, without recording.
# Use it to test the teleop before recording demonstrations with record_demonstration.launch.py.
#
# ros2 launch experiments teleop_rokoko.launch.py
# ros2 launch experiments teleop_rokoko.launch.py enable_hand_controller:=false  # hand controller runs elsewhere
# ros2 launch experiments teleop_rokoko.launch.py hand:=baby  # the baby hand: no arm teleop by default
# On macOS add enable_keyboard_runner:=false (it opens a gnome-terminal); the retargeter then runs from the start.
#
# The same teleop with the laptop camera (MediaPipe) instead of the glove; the camera node publishes the same 22 MANO
# points on the same topic, so the retargeter and its configs are the glove's:
# ros2 launch experiments teleop_rokoko.launch.py hand:=baby ingress:=webcam sim:=true enable_keyboard_runner:=false
#     sim:=true: no hand, the commanded pose in RViz (robot model + the adjusted hand keypoints)
#     adjustments:=webcam: mano_adjustment_<hand>_webcam.yaml (src/retargeter/retargeter_calibrate_camera.py)
#     instead of the glove's mano_adjustment_<hand>.yaml
#     smoothing:=auto|ema|one_euro|none (auto: one_euro with the webcam; tune it live with ros2 param set
#     /right/retargeter_node retarget/one_euro_min_cutoff 1.0 / retarget/one_euro_beta 0.01)
#     retarget_mode:=angles: copy the human joint angles instead of matching fingertip positions
#     (angle_mapping_<hand>_webcam.yaml, experiments/teleop_camera/fit_angles.py; src/retargeter/angle_retargeter.py)


def _hand_robot_description(hand_name, hand_chirality):
    """Render the hand's URDF in-memory from the xacro (hand_name: orcahand_v2 or orcahand_baby)."""
    xacro_path = os.path.join(
        get_package_share_directory("viz"),
        "models", hand_name, f"{hand_name}.urdf.xacro",
    )
    return ParameterValue(
        Command(['xacro ', xacro_path, ' hand_chirality:=', hand_chirality]),
        value_type=str,
    )


def spawn_hand_nodes(hand_chirality, enable_hand_controller=True, hand="v2", adjustments="glove", mode="fingertips",
                     smoothing="ema"):
    """
    Spawn the ORCA hand controller and the retargeter for one side.
    arg: enable_hand_controller: skip the hand controller when it is already running
        (e.g. started by controllers_and_cameras.launch.py or orcahand_v2_controller_launch.yaml).
    arg: hand: v2 (full size) or baby; selects the controller config, URDF, scheme and retargeter configs.
    """
    hand_name = f"orcahand_{hand}"
    hand_scheme_filepath = os.path.join(get_package_share_directory("viz"), "models", hand_name, f"scheme_{hand_name}.yaml")
    mano_adjustments_filepath = os.path.join(get_package_share_directory("experiments"), "cfgs", "retargeter", f"mano_adjustment_{hand_name}.yaml")
    if adjustments == "webcam":
        mano_adjustments_filepath = mano_adjustments_filepath.replace(".yaml", "_webcam.yaml")
        if not os.path.exists(mano_adjustments_filepath):
            raise FileNotFoundError(f"{mano_adjustments_filepath}: fit it with src/retargeter/retargeter_calibrate_camera.py "
                                    "and rebuild experiments")
    retargeter_cfg_filepath = os.path.join(get_package_share_directory("experiments"), "cfgs", "retargeter", f"retargeter_cfgs_{hand_name}.yaml")

    # HAND CONTROLLER NODE
    hand_controller_node = Node(
        package="hand_control",
        executable="hand_control_node.py",
        name="hand_controller_node",
        output="screen",
        namespace=hand_chirality,
        parameters=[
            {
                "hand_controller/hand_name": "orca_v2",
                "hand_controller/hand_chirality": hand_chirality,
                "hand_controller/hand_cfg_name": hand_name,
                "hand_controller/calibrate": False,
            }
        ],
    )

    angle_mapping_filepath = ""
    if mode == "angles":
        angle_mapping_filepath = os.path.join(get_package_share_directory("experiments"), "cfgs", "retargeter",
                                              f"angle_mapping_{hand_name}_webcam.yaml")
        if not os.path.exists(angle_mapping_filepath):
            raise FileNotFoundError(f"{angle_mapping_filepath}: fit it with experiments/teleop_camera/fit_angles.py")

    retargeter_node = Node(
        package="retargeter",
        executable="retargeter_node.py",
        name="retargeter_node",
        output="screen",
        namespace=hand_chirality,
        parameters=[{
            "retarget/hand_scheme": hand_scheme_filepath,
            "retarget/hand_chirality": hand_chirality,
            "retarget/mano_adjustments": mano_adjustments_filepath,
            "retarget/retargeter_cfg": retargeter_cfg_filepath,
            "robot_description": _hand_robot_description(hand_name, hand_chirality),
            "retarget/mode": mode,
            "retarget/angle_mapping": angle_mapping_filepath,
            "retarget/filter": smoothing,
        }],
    )
    return ([hand_controller_node] if enable_hand_controller else []) + [retargeter_node]



def launch_setup(context, *args, **kwargs):
    # the ORCA hands are right-handed only (src/hand_control/orca/configs/orcahand_*/right)
    LEFT_SIDE = False
    RIGHT_SIDE = True

    hand = LaunchConfiguration("hand").perform(context)
    if hand not in ("v2", "baby"):
        raise ValueError(f"hand:={hand}: use v2 or baby")
    teleop_arm = LaunchConfiguration("teleop_arm").perform(context).lower()
    # the Franka arm follows the glove's wrist only with the full-size hand on the arm, unless set explicitly
    TELEOP_ARM = (hand == "v2") if teleop_arm == "auto" else teleop_arm == "true"

    enable_hand_controller = LaunchConfiguration("enable_hand_controller").perform(context).lower() == "true"
    enable_keyboard_runner = LaunchConfiguration("enable_keyboard_runner").perform(context).lower() == "true"
    ingress = LaunchConfiguration("ingress").perform(context)
    if ingress not in ("rokoko", "webcam"):
        raise ValueError(f"ingress:={ingress}: use rokoko or webcam")
    sim = LaunchConfiguration("sim").perform(context).lower() == "true"
    adjustments = LaunchConfiguration("adjustments").perform(context)
    if adjustments not in ("glove", "webcam"):
        raise ValueError(f"adjustments:={adjustments}: use glove or webcam")
    mode = LaunchConfiguration("retarget_mode").perform(context)
    if mode not in ("fingertips", "angles"):
        raise ValueError(f"retarget_mode:={mode}: use fingertips or angles")
    smoothing = LaunchConfiguration("smoothing").perform(context)
    if smoothing == "auto":
        smoothing = "one_euro" if LaunchConfiguration("ingress").perform(context) == "webcam" else "ema"
    if smoothing not in ("ema", "one_euro", "none"):
        raise ValueError(f"smoothing:={smoothing}: use auto, ema, one_euro or none")
    if sim:
        enable_hand_controller = False
        TELEOP_ARM = False

    rokoko_ingress = Node(
                package="ingress",
                executable="rokoko_node.py",
                name="rokoko_node",
                output="log",
                parameters=[
                    {"rokoko_tracker/ip": "0.0.0.0"},
                    {"rokoko_tracker/port": 14043},
                    {"rokoko_tracker/use_coil": True}
                ],
            )

    arm_teleop_node = Node(
        package="experiments",
        executable="run_teleop_rokoko.py",
        name="arm_teleop_node",
        parameters=[
            {"enable_left": LEFT_SIDE},
            {"enable_right": RIGHT_SIDE},
        ],
        output="screen",
    )

    keyboard_ctrl = Node(
            package='experiments',
            executable='keyboard_runner.py',
            name='keyboard_runner_node',
            # Arguments are passed as a list of strings
            arguments=[
                '--teleop_pause_and_resume',
                '--teleop_back_to_init',
                '--retargeter',
            ] \
            + [arg for enabled, arg in zip([LEFT_SIDE, RIGHT_SIDE], ['--left_hand', '--right_hand']) if enabled],
            prefix='gnome-terminal  --' ,
            output='screen'
        )


    webcam_ingress = [
        Node(package="ingress", executable="mediapipe_node.py", name="mediapipe_node", output="screen"),
        Node(package="rqt_image_view", executable="rqt_image_view", name="webcam_view",
             arguments=["/ingress/right/mediapipe/annotated_image"]),
    ]

    # sim: the commanded pose (hand/policy_output -> joint_states -> TF) in RViz, no hand controller
    sim_nodes = [
        IncludeLaunchDescription(
            PathJoinSubstitution([FindPackageShare("hand_control"), "launch", "orcahand_v2_controller_launch.yaml"]),
            launch_arguments={"hand": hand, "hand_chirality": "right", "launch_hand_controller": "false",
                              "launch_rviz": "false", "calibrate": "false"}.items(),
        ),
        Node(package="rviz2", executable="rviz2", name="rviz2", output="screen",
             arguments=["-d", os.path.join(get_package_share_directory("viz"), "config/rviz", "retarget_helper.rviz")]),
    ]

    return (
        (webcam_ingress if ingress == "webcam" else [rokoko_ingress])
        + ([keyboard_ctrl] if enable_keyboard_runner else [])
        + (spawn_hand_nodes("right", enable_hand_controller, hand, adjustments, mode, smoothing) if RIGHT_SIDE else [])
        + (spawn_hand_nodes("left", enable_hand_controller, hand, adjustments, mode, smoothing) if LEFT_SIDE else [])
        + ([arm_teleop_node] if TELEOP_ARM else [])
        + (sim_nodes if sim else [])
    )


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            "hand", default_value="v2",
            description="Which ORCA hand: v2 (full size) or baby (scaled down; configs/orcahand_baby).",
        ),
        DeclareLaunchArgument(
            "teleop_arm", default_value="auto",
            description="true/false: start the Franka arm teleop; auto: only with hand:=v2.",
        ),
        DeclareLaunchArgument(
            "enable_hand_controller", default_value="true",
            description="false when the hand controller is already running elsewhere.",
        ),
        DeclareLaunchArgument(
            "ingress", default_value="rokoko",
            description="rokoko (the glove) or webcam (the laptop camera, MediaPipe; the same 22 MANO points).",
        ),
        DeclareLaunchArgument(
            "sim", default_value="false",
            description="true: no hand controller and no arm; the commanded hand pose in RViz.",
        ),
        DeclareLaunchArgument(
            "adjustments", default_value="glove",
            description="glove: mano_adjustment_<hand>.yaml (as with the glove); webcam: the camera-fitted _webcam.yaml.",
        ),
        DeclareLaunchArgument(
            "retarget_mode", default_value="fingertips",
            description="fingertips: fingertip-position optimisation; angles: copy the joint angles "
                        "(angle_mapping_<hand>_webcam.yaml, experiments/teleop_camera/fit_angles.py).",
        ),
        DeclareLaunchArgument(
            "smoothing", default_value="auto",
            description="Smoothing of the commanded angles: auto (one_euro with the webcam, ema with the glove as "
                        "before), ema, one_euro or none.",
        ),
        DeclareLaunchArgument(
            "enable_keyboard_runner", default_value="true",
            description="false to run without the keyboard_runner terminal.",
        ),
        OpaqueFunction(function=launch_setup),
    ])
