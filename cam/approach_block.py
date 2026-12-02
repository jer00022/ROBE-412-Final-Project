"""
ROBE 412 Final Project
Script for approaching the block near where the ArUco marker goes out of sight.
"""

# Requires more tuning and testing.
import math
from dataclasses import dataclass
from time import monotonic, sleep

from smartbot_irl.data import State

from smartbot_irl import Command, SensorData, SmartBot


@dataclass
class ApproachParams:
    # Distances in m, angles in rad, time in s
    stop_distance: float = 0.1  # Desired marker distance from origin (smartbot radius?)
    distance_tol: float = 0.008  # allowed stopping error
    lateral_tol: float = 0.008  # allowed sideways error

    linear_gain: float = 0.6  # higher = faster motion
    heading_gain: float = 0.6
    max_speed: float = 0.25  # m/s
    max_turn: float = 0.8  # turning rate limit
    heading_gate: float = 0.12  # only reverse when roughly aligned

    settle_time: float = 0.5  # remain stopped inside tolerance before success
    timeout: float = 90.0  # includes waiting for initial detection
    marker_id: int | None = None

    alignment_distance: float = 0.3  # distance outward from marker
    alignment_tol: float = 0.01
    rotation_tol: float = 0.01
    alignment_speed: float = 0.6  # slow forward positioning speed
    steering_gain: float = 1.25


def wrap_angle(angle: float) -> float:
    """Wrap an angle to the range [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


class ApproachBlock:
    def __init__(self, params: ApproachParams | None = None):
        self.params = params if params is not None else ApproachParams()
        self.state = 'IDLE'
        self.status = 'IDLE'
        self.reason = ''
        self.started: float | None = None
        self.settled: float | None = None
        self.block_odom: tuple[float, float] | None = None

        self.remaining = math.nan
        self.lateral_error = math.nan
        self.heading_error = math.nan
        self.alignment_point: tuple[float, float] | None = None
        self.pickup_yaw: float | None = None

    def start(self) -> None:
        """Reset behavior before approach"""
        self.state = 'CAPTURE'
        self.status = 'RUNNING'
        self.reason = ''
        self.started = monotonic()
        self.settled = None
        self.block_odom = None
        self.remaining = math.nan
        self.alignment_point = None
        self.pickup_yaw = None
        self.heading_error = None

    def _fail(self, reason: str) -> tuple[Command, str]:
        # Stop the base NOTE maybe start search?
        self.reason = reason
        self.state = 'FAILED'
        self.status = 'FAILED'
        print(f'Approach stopped: {reason}')
        return Command(linear_vel=0.0, angular_vel=0.0), self.status

    def update(self, sensors: SensorData) -> tuple[Command, str]:
        """Compute one command"""
        cmd = Command(linear_vel=0.0, angular_vel=0.0)
        if self.status != 'RUNNING':
            return cmd, self.status

        now = monotonic()
        started = self.started
        if started is None:
            return self._fail('Approach has no start time')
        if now - started > self.params.timeout:
            return self._fail('Approach timed out')

        # Read odometry
        odom = sensors.odom
        odom_ok = sensors.raw.odom is not None and all(
            math.isfinite(v) for v in (odom.x, odom.y, odom.yaw)
        )

        if not odom_ok:
            if self.state == 'CAPTURE':
                return cmd, self.status  # wait for odometry
            return self._fail('Odometry unavailable or invalid')

        c = math.cos(odom.yaw)
        s = math.sin(odom.yaw)

        match self.state:
            case 'CAPTURE':
                blocks = sensors.seen_blocks
                if blocks is None:
                    return cmd, self.status

                candidates = [
                    pose
                    for i, pose in enumerate(blocks.poses)
                    if math.isfinite(pose.x)
                    and math.isfinite(pose.y)
                    and pose.x < 0.0
                    and (
                        self.params.marker_id is None
                        or (
                            i < len(blocks.marker_ids)
                            and blocks.marker_ids[i] == self.params.marker_id
                        )
                    )
                ]
                if not candidates:
                    return cmd, self.status

                block = min(candidates, key=lambda pose: math.hypot(pose.x, pose.y))

                if abs(math.atan2(-block.y, -block.x)) > 0.35:
                    return self._fail('Not close enough for approach')

                # Store target in local odom frame
                self.block_odom = (
                    odom.x + c * block.x - s * block.y,
                    odom.y + s * block.x + c * block.y,
                )

                # Normalize the marker quaternion.
                qx, qy, qz, qw = block.qx, block.qy, block.qz, block.qw
                qnorm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)

                if not math.isfinite(qnorm) or qnorm < 1e-6:
                    return self._fail('Invalid marker orientation')

                qx, qy, qz, qw = (qx / qnorm, qy / qnorm, qz / qnorm, qw / qnorm)

                # Local X axis expressed in the robot frame.
                nx = 1.0 - 2.0 * (qy * qy + qz * qz)
                ny = 2.0 * (qx * qy + qw * qz)

                # Project onto the floor and normalize.
                length = math.hypot(nx, ny)
                if length < 0.5:
                    return self._fail('Marker face normal is not approximately horizontal')

                nx /= length
                ny /= length

                # Choose the direction from the box toward our side of its face.
                if nx * (-block.x) + ny * (-block.y) < 0.0:
                    nx, ny = -nx, -ny

                # Rotate this direction into the odometry frame.
                normal_x = c * nx - s * ny
                normal_y = s * nx + c * ny

                marker_x, marker_y = self.block_odom
                self.alignment_point = (
                    marker_x + self.params.alignment_distance * normal_x,
                    marker_y + self.params.alignment_distance * normal_y,
                )

                # Robot FRONT points outward, so its REAR points toward the box.
                self.pickup_yaw = math.atan2(normal_y, normal_x)

                self.state = 'ROTATE_TO_ALIGN'
                print(f'Alignment point: {self.alignment_point}')
                print(f'Pickup heading: {math.degrees(self.pickup_yaw):.1f} degrees')
                return cmd, self.status

            case 'ROTATE_TO_ALIGN' | 'DRIVE_TO_ALIGN':
                p = self.params
                point = self.alignment_point
                if point is None:
                    return self._fail('No alignment point')

                dx = point[0] - odom.x
                dy = point[1] - odom.y
                distance = math.hypot(dx, dy)

                if distance <= p.alignment_tol:
                    self.state = 'ROTATE_TO_BOX'
                    return cmd, self.status

                # The rear faces the point when the front points away from it.
                desired_yaw = math.atan2(-dy, -dx)
                rear_error = wrap_angle(desired_yaw - odom.yaw)

                # Begin reversing within 6 degrees. Once moving, allow up to
                # 20 degrees before stopping to re-aim.
                if self.state == 'ROTATE_TO_ALIGN':
                    if abs(rear_error) <= math.radians(6):
                        self.state = 'DRIVE_TO_ALIGN'
                elif abs(rear_error) >= math.radians(20):
                    self.state = 'ROTATE_TO_ALIGN'

                turn = p.heading_gain * rear_error
                cmd.angular_vel = max(-p.max_turn, min(p.max_turn, turn))

                if self.state == 'DRIVE_TO_ALIGN':
                    speed = min(0.12, p.max_speed, p.linear_gain * distance)
                    cmd.linear_vel = -speed

                return cmd, self.status

            case 'ROTATE_TO_BOX':
                pickup_yaw = self.pickup_yaw
                if pickup_yaw is None:
                    return self._fail('No pickup heading')

                error = wrap_angle(pickup_yaw - odom.yaw)

                if abs(error) <= self.params.rotation_tol:
                    self.state = 'APPROACH'
                else:
                    cmd.angular_vel = max(
                        -self.params.max_turn,
                        min(self.params.max_turn, self.params.heading_gain * error),
                    )

                return cmd, self.status
            case 'APPROACH':
                target = self.block_odom
                if target is None:
                    return self._fail('No saved block position')

                # Express saved target relatvie to the robot's current pose. Only odom as marker will go out of sight.
                dx = target[0] - odom.x
                dy = target[1] - odom.y
                bx = c * dx + s * dy
                by = -s * dx + c * dy

                self.remaining = -bx - self.params.stop_distance
                self.lateral_error = by
                # Compare the target with the rear direction (reverse)
                pickup_yaw = self.pickup_yaw
                if pickup_yaw is None:
                    return self._fail('No pickup heading')

                self.heading_error = wrap_angle(pickup_yaw - odom.yaw)

                if self.remaining < -self.params.distance_tol:
                    return self._fail('Passed the stopping point')

                at_target = (
                    abs(self.remaining) <= self.params.distance_tol
                    and abs(by) <= self.params.lateral_tol
                    and abs(self.heading_error) <= self.params.rotation_tol
                )

                if at_target:
                    settled = self.settled
                    if settled is None:
                        settled = now
                        self.settled = settled
                    if now - settled >= self.params.settle_time:
                        self.state = 'DONE'
                        self.status = 'SUCCESS'
                        print('Approach complete; ready for pickup')
                    return cmd, self.status

                self.settled = None
                p = self.params

                # Signed sideways displacement of the robot from the pickup line.
                # pickup_yaw points outward from the box along the desired line.
                cross_track = dx * math.sin(pickup_yaw) - dy * math.cos(pickup_yaw)

                if self.remaining > p.distance_tol:
                    # Angle the reversing robot back toward the pickup line.
                    # A robot left of the line needs its rear to move right.
                    correction = math.atan2(cross_track, 0.08)
                    correction = max(-0.20, min(0.20, correction))
                    desired_yaw = pickup_yaw + correction
                    steering_error = wrap_angle(desired_yaw - odom.yaw)

                    if abs(steering_error) < p.heading_gate:
                        speed = min(0.12, p.max_speed, p.linear_gain * self.remaining)
                        cmd.linear_vel = -speed
                else:
                    # At pickup depth, square up before allowing the arm to move.
                    steering_error = self.heading_error

                    if abs(steering_error) <= p.rotation_tol and abs(by) > p.lateral_tol:
                        return self._fail('At pickup depth but off-center')

                turn = p.heading_gain * steering_error
                cmd.angular_vel = max(-p.max_turn, min(p.max_turn, turn))

            case _:
                return self._fail(f'Unknown approach state: {self.state}')

        return cmd, self.status


def main(log_file: str = 'approach') -> None:
    """standalone approach test without pickup"""
    robot_number = 2
    host = '192.168.33.2'
    controller_rate = 20.0

    params = ApproachParams()
    approach = ApproachBlock(params)
    states = State()
    bot = SmartBot(mode='real', drawing=False, smartbot_num=robot_number)

    try:
        bot.init(host=host, port=9090, yaml_path='default_conf.yml')
        print('Waiting for odom and one rear block')
        approach.start()

        while True:
            loop_start = monotonic()
            sensors = bot.read()
            cmd, status = approach.update(sensors)
            bot.write(cmd)
            bot.spin()

            if status in ('SUCCESS', 'FAILED'):
                break

            sleep(max(0.0, 1.0 / controller_rate - (monotonic() - loop_start)))

    except KeyboardInterrupt:
        print('\nApproach interrupted')
    finally:
        bot.write(Command(linear_vel=0.0, angular_vel=0.0))


if __name__ == '__main__':
    main()  # test and tune
