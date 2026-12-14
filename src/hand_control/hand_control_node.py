#!/usr/bin/env python3
import rclpy
import rclpy.executors
from rclpy.node import Node
import numpy as np
from std_msgs.msg import Float32MultiArray, Int32MultiArray
from std_srvs.srv import SetBool
import os
from ament_index_python.packages import get_package_share_directory


HEALTH_EVERY_N_READS = 100  # the state is read at 100 Hz


class HandControllerNode(Node):
    def __init__(self, debug=False):
        super().__init__("hand_controller_node")

        # Determine which hand controller to use
        self.declare_parameter("hand_controller/hand_name", "orca_v2")
        self.declare_parameter("hand_controller/hand_chirality", "right")
        self.declare_parameter("hand_controller/calibrate", False)
        self.declare_parameter('hand_controller/compliant_test_mode', False)
        # true: switch the torque off when the node exits (Ctrl+C), so a stopped session does not keep heating the motors
        self.declare_parameter('hand_controller/torque_off_on_exit', False)

        self.hand_name = self.get_parameter("hand_controller/hand_name").value
        self.chirality = self.get_parameter("hand_controller/hand_chirality").value
        self.calibrate = self.get_parameter("hand_controller/calibrate").value
        self.compliant_test_mode = self.get_parameter('hand_controller/compliant_test_mode').value
        self.get_logger().info(f"Hand Controller Node Started with hand: {self.hand_name}")
        self.get_logger().info(f"Hand Controller Node Started with chirality: {self.chirality}")

        # Franka gripper
        if self.hand_name == "franka_hand":
            from franka_gripper.hand_controller import HandController as FrankaGripperHandController
            self._hc = FrankaGripperHandController(hand_chirality = "right" if self.get_parameter("hand_controller/hand_chirality").value == "right" else "left")

        # Orca v2 hand, driven through the orca_core package
        elif self.hand_name == "orca_v2":
            self.declare_parameter('hand_controller/hand_cfg_name', 'orcahand_v2')
            hand_cfg_name = self.get_parameter('hand_controller/hand_cfg_name').value
            # servo acceleration ramp (raw ACC register) instead of config.yaml's servo_acceleration_raw; -1: the config's
            self.declare_parameter('hand_controller/servo_acceleration_raw', -1)
            acceleration_raw = self.get_parameter('hand_controller/servo_acceleration_raw').value
            # every motor's goal-current limit (mA) instead of config.yaml's max_current; -1: the config's
            self.declare_parameter('hand_controller/max_current_ma', -1)
            max_current_ma = self.get_parameter('hand_controller/max_current_ma').value
            # the current every joint is calibrated with (mA) instead of config.yaml's calibration_current; -1: the config's
            self.declare_parameter('hand_controller/calibration_current_ma', -1)
            calibration_current_ma = self.get_parameter('hand_controller/calibration_current_ma').value
            # the motor bus's serial port instead of config.yaml's `port` ("": env ORCA_HAND_PORT, else the config's);
            # needed when two hands are plugged in (competition app), a /dev/serial/by-id/... path
            self.declare_parameter('hand_controller/port', '')
            port = self.get_parameter('hand_controller/port').value

            config_dir_path = os.path.join(
                get_package_share_directory("hand_control"),
                "orca",
                "configs",
                hand_cfg_name
            )
            # publisher for sensor values (in radians)
            self.joint_angle_pub = self.create_publisher(Float32MultiArray, f'/{self.chirality}/hand/joint_position_from_motor', 10)
            self.joint_velocity_pub = self.create_publisher(Float32MultiArray, f'/{self.chirality}/hand/joint_velocity_from_motor', 10)

            # motor health, in joint order: currents (mA) with every state read, temperatures (deg C), supply
            # voltages (V) and servo status bytes once per second
            self.motor_current_pub = self.create_publisher(Float32MultiArray, f'/{self.chirality}/hand/motor_current', 10)
            self.motor_temperature_pub = self.create_publisher(Float32MultiArray, f'/{self.chirality}/hand/motor_temperature', 10)
            self.motor_voltage_pub = self.create_publisher(Float32MultiArray, f'/{self.chirality}/hand/motor_voltage', 10)
            self.motor_status_pub = self.create_publisher(Int32MultiArray, f'/{self.chirality}/hand/motor_status', 10)
            self._health_countdown = 0

            from faive_system.src.hand_control.orca.hand_controller_v2 import OrcaHandV2
            # orca_core requires the file name config.yaml; calibration.yaml is stored next to it
            # max_current_ma only when set: the default also runs with an older hand_controller_v2.py
            self._hc = OrcaHandV2(os.path.join(config_dir_path, self.chirality, "config.yaml"),
                                  acceleration_raw=None if acceleration_raw < 0 else int(acceleration_raw),
                                  **({} if max_current_ma < 0 else dict(max_current_ma=int(max_current_ma))),
                                  **({} if calibration_current_ma < 0 else
                                     dict(calibration_current_ma=int(calibration_current_ma))),
                                  **({} if not port else dict(port=str(port))))
            # calibrate_wrist: with calibrate, also recalibrate an already calibrated wrist (orca_core skips it otherwise)
            self.declare_parameter('hand_controller/calibrate_wrist', False)
            calibrate_wrist = self.get_parameter('hand_controller/calibrate_wrist').value
            self._hc.init_joints(calibrate=self.calibrate, initialize=True, compliant_test_mode=self.compliant_test_mode,
                                 **({"calibrate_wrist": True} if calibrate_wrist else {}))
            self.get_logger().info(
                f"Servo acceleration {self._hc.servo_profile['servo_acceleration_raw']} (raw) on every motor; "
                "the sim's ORCA_V2_SERVO_ACCEL must come from chirps recorded with the same value")
            self.get_logger().info(
                "Max current " + (f"{self._hc.max_current_ma} mA" if getattr(self._hc, "max_current_ma", None) is not None
                                  else "from config.yaml") + " (goal-current limit of every motor"
                + (f"; the wrist's: {self._hc.wrist_max_current_ma} mA, config.yaml's wrist_max_current)"
                   if getattr(self._hc, "wrist_max_current_ma", None) is not None else ")"))
            self._orca_timer = self.create_timer(
                0.01, # seconds
                self.orca_v2_control_cb,  # callback
            )

        else:
            raise NotImplementedError("Hand name not recognized")

        self.joint_angle_sub = self.create_subscription(
            Float32MultiArray, f"/{self.chirality}/hand/policy_output", self.joint_angle_cb, 0
        )
        
        # Add emergency stop service, kills itself when value is True
        self.estop_service = self.create_service(
            SetBool, f"/{self.chirality}/hand/estop", self.faive_estop_cb
        )

        # Service to enable/disable torque on the underlying hand controller.
        self.torque_service = self.create_service(
            SetBool,
            f"/{self.chirality}/hand/set_torque_enabled",
            self.set_torque_enabled_cb,
        )

    def joint_angle_cb(self, msg):
        num_motors = self._hc.num_motors
        if len(msg.data) != num_motors:
            self.get_logger().error(f"Expected {num_motors} joint angles, got {len(msg.data)}")
            return
        joint_angles = np.array(msg.data)
        joint_angles = np.rad2deg(joint_angles)
        if self.hand_name == "orca_v2":
            self._hc.set_joint_pos_array(joint_angles)
        else:
            self._hc.command_joint_angles(joint_angles)


    def orca_v2_control_cb(self):
        """
        publish joint angles and velocities from the orca_core hand to ROS
        """
        q_deg, qd_deg = self._hc.read_joint_state()
        self.joint_angle_pub.publish(Float32MultiArray(data=np.deg2rad(q_deg).astype(np.float32)))
        self.joint_velocity_pub.publish(Float32MultiArray(data=np.deg2rad(qd_deg).astype(np.float32)))
        if self._hc.last_current_ma is not None:
            self.motor_current_pub.publish(Float32MultiArray(data=self._hc.last_current_ma.astype(np.float32)))
        self._health_countdown -= 1
        if self._health_countdown <= 0:  # once per second: one more bus read in this cycle
            self._health_countdown = HEALTH_EVERY_N_READS
            try:
                temp, volt, status = self._hc.read_health()
            except Exception as e:  # a failed health read must never stop the control loop
                self.get_logger().warn(f"Motor health read failed: {e}", throttle_duration_sec=10.0)
                return
            self.motor_temperature_pub.publish(Float32MultiArray(data=np.asarray(temp, dtype=np.float32)))
            if volt is not None:
                self.motor_voltage_pub.publish(Float32MultiArray(data=np.asarray(volt, dtype=np.float32)))
                self.motor_status_pub.publish(Int32MultiArray(data=[int(v) for v in status]))


    def set_torque_enabled_cb(self, request, response):
        """
        Enable or disable torque on the underlying hand controller via a SetBool service.
        """
        try:
            if request.data:
                self._hc.enable_torque()
                self.get_logger().info("Torque enabled via service")
                response.success = True
                response.message = "Torque enabled"
            else:
                self._hc.disable_torque()
                self.get_logger().info("Torque disabled via service")
                response.success = True
                response.message = "Torque disabled"
        except Exception as e:
            self.get_logger().error(f"Failed to set torque: {e}")
            response.success = False
            response.message = str(e)
        return response

    def faive_estop_cb(self, request, response):
        if request.data:
            self.get_logger().warn("Emergency stop received, shutting down")
            if self.hand_name == "orca_v2":
                # stop reading and commanding before the bus goes away. Without this, an e-stop crashes the node
                if not self._orca_timer.is_canceled():
                    self._orca_timer.cancel()
                    self.destroy_subscription(self.joint_angle_sub)
                    self._hc.disconnect()
            else:
                self._hc.disable_torque()
                self._hc.disconnect_from_dynamixels()

            response.success = True
            response.message = "Emergency stop executed"
            return response
        else:
            response.success = False
            response.message = "contents not True, Emergency stop not executed"
            return response

def main(args=None):
    rclpy.init(args=args)
    node = HandControllerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if node.get_parameter('hand_controller/torque_off_on_exit').value:
            try:
                node._hc.disable_torque()
            except Exception as e:
                print(f"Could not switch the torque off: {e}")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == "__main__":
    main()
