"""
ROBE 412 Final Project
Script for approaching the block near where the ArUco marker goes out of sight. 
"""
import math
from dataclasses import dataclass
from time import monotonic, sleep, time

from smartbot_irl import Command, SensorData, SmartBot
from smartbot_irl.data import State, timestamp

@dataclass
class ApproachParams:
    # Distances in m, angles in rad, time in s
    stop_distance: float = 0.01 # Desired marker distance from origin (smartbot radius?)
    distance_tol: float = 0.01 # allowed stopping error
    lateral_tol: float = 0.015 # allowed sideways error

    linear_gain: float = 0.4 # higher = faster motion
    heading_gain: float = 0.8
    max_speed: float = 0.5 # m/s
    max_turn: float = 0.15 # turning rate limit
    heading_gate: float = 0.12 # only reverse when roughly aligned

    settle_time: float = 0.5 # remain stopped inside tolerance before success
    timeout: float = 45.0 # includes waiting for initial detection 
    marker_id: int | None = None  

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

    def start(self) -> None: 
        """Reset behavior before approach"""
        self.state = 'CAPTURE'
        self.status = 'RUNNING'
        self.reason = ''
        self.started = monotonic()
        self.settled = None
        self.block_odom = None
        self.remaining = math.nan
        self.lateral_error = None 
        self.heading_error = None 

    def _fail(self, reason: str) -> tuple[Command, str]:
        # Stop the base NOTE maybe start search? 
        self.reason = reason
        self.state = 'FAILED' 
        self.status = 'FAILED'
        print(f'Approach stopped: {reason}')
        return Command(linear_vel = 0.0, angular_vel = 0.0), self.status

    def update(self, sensors: SensorData)->tuple[Command, str]:
        """ Compute one command"""
        cmd = Command(linear_vel=0.0, angular_vel = 0.0)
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
        odom_ok = sensors.raw.odom is not None and all(math.isfinite(v) for v in (odom.x, odom.y, odom.yaw))

        if not odom_ok:
            if self.state == 'CAPTURE':
                return cmd, self.status #wait for odometry
            return self._fail("Odometry unavailable or invalid")

        c = math.cos(odom.yaw)
        s = math.sin(odom.yaw)

        match self.state: 
            case 'CAPTURE': 
                blocks = sensors.seen_blocks
                if blocks is None:
                    return cmd, self.status

                candidates = [
                    pose for i, pose in enumerate(blocks.poses)
                    if math.isfinite(pose.x) and math.isfinite(pose.y)
                    and pose.x < 0.0
                    and (
                        self.params.marker_id is None
                        or (i < len(blocks.marker_ids)
                            and blocks.marker_ids[i] == self.params.marker_id)
                    )
                ]
                if len(candidates) != 1:
                    return cmd, self.status  # Wait rather than choose ambiguously.

                block = candidates[0] 
                if abs(math.atan2(-block.y, -block.x)) > 0.35: 
                    return self._fail('Not close enough for approach')

                # Store target in local odom frame
                self.block_odom = (
                    odom.x + c * block.x - s * block.y,
                    odom.y + s * block.x + c * block.y,
                )

                self.state = 'APPROACH'
                print(f'Saved block in odometry frame: {self.block_odom}')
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
                self.heading_error = math.atan2(-by, -bx)

                if self.remaining < -self.params.distance_tol:
                    return self._fail('Passed the stopping point')

                at_target = (abs(self.remaining) <= self.params.distance_tol and abs(by) <= self.params.lateral_tol)

                if at_target:
                    settled = self.settled
                    if settled is None:
                        settled = now
                        self.settled = settled
                    if now - settled >= self.params.settle_time:
                        self.state = 'DONE'
                        self.status = 'SUCCESS'
                        print('Approach complete; ready for pickup')
                    return cmd, self. status

                self.settled = None
                # Angular P control limited in both directions
                turn = self.params.heading_gain * self.heading_error
                cmd.angular_vel = max(-self.params.max_turn, min(self.params.max_turn, turn))

                # Linear P control slows as distance decreases 
                if (self.remaining > self.params.distance_tol and abs(self.heading_error) < self.params.heading_gate):
                    speed = min(self.params.max_speed, self.params.linear_gain*self.remaining)
                    cmd.linear_vel = -speed


            case _:
                return self._fail(f'Unknown approach state: {self.state}')

        return cmd, self.status


def main(log_file: str = 'approach')->None:
    """ standalone approach test without pickup"""
    robot_number = 2
    host = '192.168.33.2'
    controller_rate = 20.0

    params = ApproachParams() 
    approach = ApproachBlock(params)
    states = State()
    bot = SmartBot(mode = 'real', drawing = False, smartbot_num = robot_number)

    try:
        bot.init(host=host, port=9090, yaml_path = 'default_conf.yml')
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
        print("\nApproach interrupted")
    finally:
        bot.write(Command(linear_vel=0.0, angular_vel=0.0))

if __name__ == '__main__':
    main() # test and tune 