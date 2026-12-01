"""Remember one stationary block, reverse toward it using odometry, then pick up."""

import argparse
import math
from dataclasses import dataclass, field
from time import monotonic, sleep, time

from smartbot_irl.data import State, timestamp
from smartbot_irl.utils import check_realtime

import fixed_position_pickup as pickup
from smartbot_irl import Command, SmartBot, SmartBotType


@dataclass
class Params:
    stop_distance: float = 0.01  # important param for approach distance from the block. smaller values drive closer to the block
    approach_only: bool = False
    marker_id: int | None = None
    max_speed: float = 0.3
    max_turn: float = 0.15
    linear_gain: float = 0.4
    heading_gain: float = 0.8
    heading_gate: float = 0.12
    distance_tol: float = 0.01
    lateral_tol: float = 0.015
    settle_time: float = 0.5
    max_travel: float = 2
    timeout: float = 45.0
    t0: float = 0.0
    started: float | None = None
    settled: float | None = None
    state: str = 'CAPTURE'
    block_world: tuple[float, float] | None = None
    previous_odom: tuple[float, float, float] | None = None
    travel: float = 0.0
    pickup_params: pickup.Params = field(default_factory=pickup.Params)


def to_world(x, y, odom):
    c, s = math.cos(odom.yaw), math.sin(odom.yaw)
    return odom.x + c * x - s * y, odom.y + s * x + c * y


def to_base(point, odom):
    dx, dy = point[0] - odom.x, point[1] - odom.y
    c, s = math.cos(odom.yaw), math.sin(odom.yaw)
    return c * dx + s * dy, -s * dx + c * dy


def step(bot: SmartBotType, params: Params, states: State) -> None:
    now = monotonic()
    if params.started is None:
        params.started = now
    if params.state in ('DONE', 'FAILED'):
        bot.write(Command())
        return
    if params.state == 'PICKUP':
        pickup.step(bot, params.pickup_params, states)
        if params.pickup_params.state == 'DONE':
            params.state = 'DONE'
        return

    sensors = bot.read()
    odom = sensors.odom
    cmd = Command(linear_vel=0.0, angular_vel=0.0)
    reason = ''
    bx = by = math.nan

    odom_available = sensors.raw.odom is not None
    odom_status = 'OK' if odom_available else 'MISSING'
    odom_finite = all(math.isfinite(v) for v in (odom.x, odom.y, odom.yaw))
    odom_ok = odom_available and odom_finite

    if now - params.started > params.timeout:
        reason = 'Approach timed out'
    elif not odom_ok:
        params.settled = None
        if params.state != 'CAPTURE':
            reason = (
                'Odometry unavailable or expired in SmartBot'
                if not odom_available
                else 'Odometry contains invalid coordinates'
            )
        # Wait stopped for the first odometry message before capturing a target.
    else:
        previous = params.previous_odom
        if previous is not None:
            delta = math.hypot(odom.x - previous[0], odom.y - previous[1])
            yaw_delta = math.atan2(
                math.sin(odom.yaw - previous[2]), math.cos(odom.yaw - previous[2])
            )
            params.travel += delta
            if delta > 0.10 or abs(yaw_delta) > 0.35:
                reason = 'Odometry jumped; target is no longer trustworthy'
        params.previous_odom = (odom.x, odom.y, odom.yaw)
        if params.travel > params.max_travel:
            reason = 'Approach travel limit exceeded'

        if not reason and params.state == 'CAPTURE':
            if sensors.seen_blocks is not None:
                candidates = [
                    pose
                    for i, pose in enumerate(sensors.seen_blocks.poses)
                    if math.isfinite(pose.x)
                    and math.isfinite(pose.y)
                    and pose.x < 0
                    and (
                        params.marker_id is None
                        or (
                            i < len(sensors.seen_blocks.marker_ids)
                            and sensors.seen_blocks.marker_ids[i] == params.marker_id
                        )
                    )
                ]
                if len(candidates) == 1:
                    block = candidates[0]
                    if abs(math.atan2(-block.y, -block.x)) > 0.35:
                        reason = 'Start with the block roughly centered behind the robot'
                    else:
                        params.block_world = to_world(block.x, block.y, odom)
                        params.state = 'APPROACH'
                        print(f'Saved block in odometry frame: {params.block_world}')
                # Wait stopped if detections are absent or ambiguous.
        elif not reason and params.state in ('APPROACH', 'SETTLE'):
            target = params.block_world
            if target is None:
                reason = 'No saved target'
            else:
                bx, by = to_base(target, odom)
                remaining = -bx - params.stop_distance
                heading = math.atan2(-by, -bx)
                if remaining < -params.distance_tol:
                    reason = 'Passed the configured stopping point'
                elif abs(remaining) <= params.distance_tol and abs(by) <= params.lateral_tol:
                    params.state = 'SETTLE'
                    if params.settled is None:
                        params.settled = now
                    if now - params.settled >= params.settle_time:
                        params.state = 'DONE' if params.approach_only else 'PICKUP'
                        params.pickup_params.t0 = params.t0
                        print(f'Approach complete; next state: {params.state}')
                else:
                    params.state = 'APPROACH'
                    params.settled = None
                    cmd.angular_vel = max(
                        -params.max_turn, min(params.max_turn, params.heading_gain * heading)
                    )
                    if remaining > params.distance_tol and abs(heading) < params.heading_gate:
                        cmd.linear_vel = -min(params.max_speed, params.linear_gain * remaining)

    if reason:
        params.state = 'FAILED'
        cmd = Command()
        print(f'Approach stopped: {reason}')
    bot.write(cmd)
    states.append_row(
        rowdict={
            't_epoch': time(),
            't_elapsed': time() - params.t0,
            'approach_state': params.state,
            'reason': reason,
            'block_world_x': params.block_world[0] if params.block_world else math.nan,
            'block_world_y': params.block_world[1] if params.block_world else math.nan,
            'estimated_block_x': bx,
            'estimated_block_y': by,
            'odom_status': odom_status,
            'odom_finite': odom_finite,
            'odom_stamp_sec': odom.stamp_sec,
            'odom_stamp_nanosec': odom.stamp_nanosec,
            'odom_x': odom.x,
            'odom_y': odom.y,
            'odom_yaw': odom.yaw,
            'travel': params.travel,
            'linear_vel': cmd.linear_vel,
            'angular_vel': cmd.angular_vel,
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--robot', type=int, default=2)
    parser.add_argument('--host', default=None)
    parser.add_argument('--stop-distance', type=float, default=Params.stop_distance)
    parser.add_argument('--marker-id', type=int, default=None)
    parser.add_argument('--approach-only', action='store_true')
    args = parser.parse_args()
    if not math.isfinite(args.stop_distance) or args.stop_distance <= 0:
        parser.error('--stop-distance must be finite and positive')
    params = Params(
        stop_distance=args.stop_distance,
        approach_only=args.approach_only,
        marker_id=args.marker_id,
        t0=time(),
    )
    states = State()
    bot = SmartBot(mode='real', drawing=False, smartbot_num=args.robot)
    try:
        bot.init(host=args.host or f'192.168.33.{args.robot}', port=9090)
        print('Waiting for odometry and one rear block. Motion starts after capture.')
        while params.state not in ('DONE', 'FAILED'):
            start = time()
            tick = monotonic()
            step(bot, params, states)
            check_realtime(start_t=start)
            bot.spin()
            sleep(max(0, 0.05 - (monotonic() - tick)))
        print(f'Finished: {params.state}')
    except KeyboardInterrupt:
        print('Interrupted')
    finally:
        try:
            bot.write(Command())
        finally:
            try:
                bot.shutdown()
            finally:
                filename = f'final_approach_pickup_{timestamp()}.csv'
                states.iloc[1:].to_csv(filename, index=False)
                print(f'Saved {filename}')


if __name__ == '__main__':
    main()
