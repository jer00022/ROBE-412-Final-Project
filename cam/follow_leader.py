"""Follow a moving leader tag using gap control and pure pursuit."""

import math
from dataclasses import dataclass
from time import monotonic, sleep, time

from smartbot_irl import Command, SensorData, SmartBot


@dataclass
class FollowParams:
    target_id: int = 25  # leader target id
    desired_distance: float = 0.25  # middle of .25 to .5 required following distance
    distance_tol: float = 0.02  # Reverse only if closer than this tolerance.

    distance_offset: float = 0.0
    minimum_distance: float = 0.25  # Stop all motion at/below this calibrated gap.

    linear_gain: float = 1.5
    rotational_gain: float = 2
    heading_tol: float = 0.01
    max_speed: float = 0.5  # m/s
    max_turn: float = 0.8  # rad/s

    lost_wait: float = 0.5  # Stop briefly before beginning a search, seconds.
    search_speed: float = 0.15  # Rotate in place to reacquire, rad/s.
    search_timeout: float = 180.0  # Maximum continuous time without a target.
    max_reverse_speed: float = 0.15  # m/s
    dropout_hold: float = 1  # seconds
    steering_gain: float = 6

    spiral_speed: float = 0.05
    spiral_start_radius: float = 0.10
    spiral_max_radius: float = 0.30


class Follow:
    def __init__(self, params: FollowParams | None = None):
        self.params = params if params is not None else FollowParams()
        self.state = 'IDLE'
        self.status = 'IDLE'
        self.reason = ''
        self.missing_since: float | None = None
        self.search_direction = 1.0
        self.distance = math.nan
        self.distance_error = math.nan
        self.heading_error = math.nan
        self.target_visible = False
        self.in_distance_band = False
        self.too_close = False
        self.last_linear = 0.0
        self.last_angular = 0.0
        self.acquired_leader = False

    def start(self) -> None:
        self.state = 'WAITING'
        self.status = 'RUNNING'
        self.reason = ''
        self.missing_since = None
        self.search_direction = 1.0
        self.distance = math.nan
        self.distance_error = math.nan
        self.heading_error = math.nan
        self.target_visible = False
        self.in_distance_band = False
        self.too_close = False
        self.acquired_leader = False
        self.last_linear = 0.0
        self.last_angular = 0.0

    def update(self, sensors: SensorData) -> tuple[Command, str]:
        """Run once per cycle"""
        cmd = Command(linear_vel=0.0, angular_vel=0.0)
        if self.status != 'RUNNING':
            return cmd, self.status

        now = monotonic()
        p = self.params
        blocks = sensors.seen_blocks
        target = None
        if blocks is not None:
            # One leader block, use its first valid front tag detection
            for marker_id, pose in zip(blocks.marker_ids, blocks.poses):
                if (
                    marker_id == p.target_id
                    and math.isfinite(pose.x)
                    and math.isfinite(pose.y)
                    and pose.x > 0.0
                ):
                    target = pose
                    break

        self.target_visible = target is not None

        if target is None:
            if self.missing_since is None:
                self.missing_since = now

            missing_time = now - self.missing_since
            self.in_distance_band = False

            if missing_time >= p.search_timeout:
                self.state = 'FAILED'
                self.status = 'FAILED'
                self.reason = (
                    f'Front tag {p.target_id} lost'
                    if self.acquired_leader
                    else f'Front tag {p.target_id} never acquired after pickup'
                )

            elif self.acquired_leader and missing_time < p.dropout_hold:
                self.state = 'HOLD'
                scale = 1.0 - missing_time / p.dropout_hold
                cmd.linear_vel = self.last_linear * scale
                cmd.angular_vel = self.last_angular * scale

            else:
                self.state = 'SEARCH'

                # Start each spiral at its smallest radius.
                search_time = missing_time
                if self.acquired_leader:
                    search_time -= p.dropout_hold

                radius = min(
                    p.spiral_max_radius,
                    p.spiral_start_radius + 0.015 * search_time,
                )
                speed = min(p.spiral_speed, p.max_speed, p.max_turn * radius)
                cmd.linear_vel = speed
                cmd.angular_vel = speed / radius

            return cmd, self.status

        # A valid front detection reaches this line.
        self.acquired_leader = True

        self.missing_since = None
        self.state = 'TRACK'

        x = target.x
        y = target.y
        range_sq = x * x + y * y

        self.distance = math.sqrt(range_sq) - p.distance_offset
        self.distance_error = self.distance - p.desired_distance
        self.heading_error = math.atan2(y, x)
        self.in_distance_band = 0.25 <= self.distance <= 0.50
        self.too_close = self.distance <= p.minimum_distance

        speed = 0.0
        turn = 0.0

        if not self.too_close and self.distance_error > 0.0:
            curvature = p.steering_gain * 2.0 * y / range_sq
            speed = min(p.max_speed, p.linear_gain * self.distance_error)

            if curvature != 0.0:
                speed = min(speed, p.max_turn / abs(curvature))

            turn = speed * curvature

        cmd.linear_vel = speed
        cmd.angular_vel = turn
        self.last_linear = speed
        self.last_angular = turn
        return cmd, self.status


def main(log_file: str = 'follow') -> None:
    """Standalone leader-follower test without pickup"""
    robot_number = 2
    host = '192.168.33.2'
    controller_rate = 20.0

    params = FollowParams()
    follow = Follow(params)
    bot = SmartBot(mode='real', drawing=False, smartbot_num=robot_number)

    try:
        bot.init(host=host, port=9090, yaml_path='default_conf.yml')
        t0 = time()
        print(f'Following front tag ID {params.target_id}; motion starts on detection.')
        follow.start()

        while True:
            loop_start = monotonic()
            sensors = bot.read()
            cmd, status = follow.update(sensors)
            bot.write(cmd)
            bot.spin()

            if status in ('SUCCESS', 'FAILED'):
                break
            sleep(max(0.0, 1.0 / controller_rate - (monotonic() - loop_start)))

    except KeyboardInterrupt:
        print('\nFollow interrupted.')
    finally:
        try:
            bot.write(Command(linear_vel=0.0, angular_vel=0.0))
        finally:
            bot.shutdown()


if __name__ == '__main__':
    main()
