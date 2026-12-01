"""Follow a moving leader tag using forward distance and heading p control"""

# NEED TO GET IT TO TURN AND MOVE AT SAME TIME FOR SOME REASON IT WONT
import math
from dataclasses import dataclass
from time import monotonic, sleep, time

from smartbot_irl import Command, SensorData, SmartBot


@dataclass
class FollowParams:
    target_id: int = 25  # leader target id
    desired_distance: float = 0.375  # middle of .25 to .5 required following distance
    distance_tol: float = 0.02

    distance_offset: float = 0.0
    minimum_distance: float = 0.25  # Stop all motion at/below this calibrated gap.

    linear_gain: float = 4
    rotational_gain: float = 3
    heading_tol: float = 0.3
    max_speed: float = 1  # m/s
    max_turn: float = 0.75  # rad/s

    lost_wait: float = 0.5  # Stop briefly before beginning a search, seconds.
    search_speed: float = 0.15  # Rotate in place to reacquire, rad/s.
    search_timeout: float = 15.0  # Maximum continuous time without a target.
    max_reverse_speed: float = 0.15  # m/s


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
        self.in_distance_band = False
        if target is None:
            self.distance = math.nan
            self.distance_error = math.nan
            self.heading_error = math.nan

            if self.missing_since is None:
                self.missing_since = now

            if now - self.missing_since >= p.search_timeout:
                self.state = 'FAILED'
                self.status = 'FAILED'
                self.reason = 'Leader tag not reacquired before timeout'
                print(self.reason)
            else:
                self.state = 'SEARCH'
                cmd.angular_vel = self.search_direction * min(p.search_speed, p.max_turn)

            return cmd, self.status

        self.missing_since = None
        self.distance = math.hypot(target.x, target.y) - p.distance_offset
        self.distance_error = self.distance - p.desired_distance
        self.heading_error = math.atan2(target.y, target.x)
        self.in_distance_band = 0.25 <= self.distance <= 0.50

        # Remember which way to search if the tag disappears.
        if abs(self.heading_error) > p.heading_tol:
            self.search_direction = 1.0 if self.heading_error > 0.0 else -1.0

        # Check proximity before assigning any movement.
        self.too_close = self.distance <= p.minimum_distance
        self.state = 'TRACK'

        # Turn toward the leader, including while backing away.
        if abs(self.heading_error) > p.heading_tol:
            cmd.angular_vel = max(
                -p.max_turn,
                min(p.max_turn, p.rotational_gain * self.heading_error),
            )

        # Signed P control:
        # too far -> forward; too close -> backward.
        if abs(self.distance_error) > p.distance_tol:
            speed = p.linear_gain * self.distance_error

            cmd.linear_vel = max(
                -p.max_reverse_speed,
                min(p.max_speed, speed),
            )

            # Reduce forward speed on sharp turns.
            # Keep reverse available when backing away from a close leader.
        # if cmd.linear_vel > 0.0:
        #   cmd.linear_vel *= max(0.0, math.cos(self.heading_error))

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
