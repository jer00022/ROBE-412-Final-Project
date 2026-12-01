"""Pick up a pre-positioned block using the existing SmartBot arm presets.

Sequence: close gripper -> STOW -> HOLD -> DOWN -> open gripper -> HOLD.
"""

from dataclasses import dataclass
from time import monotonic, sleep, time

from smartbot_irl.data import State, timestamp
from smartbot_irl.utils import SmartLogger, check_realtime, logging

from smartbot_irl import Command, SmartBot, SmartBotType

logger = SmartLogger(level=logging.INFO)


@dataclass
class Params:
    """Robot selection, arm presets, and timing values to tune on the robot."""

    robot_number: int = 2
    host: str = '192.168.33.2'
    stow_preset: str = 'STOW'
    intermediate_preset: str = 'HOLD'
    pickup_preset: str = 'DOWN'
    carry_preset: str = 'HOLD'
    close_time: float = 2.0
    stow_time: float = 3.0
    intermediate_time: float = 3.0
    lower_time: float = 3.0
    open_time: float = 1.5
    lift_time: float = 3.0
    controller_rate: float = 20.0

    t0: float = 0.0
    state: str = 'CLOSE'
    state_started: float | None = None


def step(bot: SmartBotType, params: Params, states: State) -> None:
    """Advance one step of the timed pickup; never block waiting for the arm."""
    t = time()
    now = monotonic()
    sensors = bot.read()
    cmd = Command(linear_vel=0.0, angular_vel=0.0)

    state_started = params.state_started
    entering = state_started is None
    if state_started is None:
        state_started = now
        params.state_started = state_started
        logger.info(f'Pickup: {params.state}')
    state_elapsed = now - state_started
    active_state = params.state
    next_state = active_state

    # Send each arm/gripper command once on state entry, as in keyboard teleop.
    # Every step still sends zero base velocity, including while the arm moves.
    match active_state:
        case 'CLOSE':
            if entering:
                cmd.gripper_closed = True
            if state_elapsed >= params.close_time:
                next_state = 'STOW'
        case 'STOW':
            if entering:
                cmd.manipulator_presets = params.stow_preset
            if state_elapsed >= params.stow_time:
                next_state = 'INTERMEDIATE'
        case 'INTERMEDIATE':
            if entering:
                cmd.manipulator_presets = params.intermediate_preset
            if state_elapsed >= params.intermediate_time:
                next_state = 'LOWER'
        case 'LOWER':
            if entering:
                cmd.manipulator_presets = params.pickup_preset
            if state_elapsed >= params.lower_time:
                next_state = 'OPEN'
        case 'OPEN':
            if entering:
                cmd.gripper_closed = False
            if state_elapsed >= params.open_time:
                next_state = 'LIFT'
        case 'LIFT':
            if entering:
                cmd.manipulator_presets = params.carry_preset
            if state_elapsed >= params.lift_time:
                next_state = 'DONE'
        case 'DONE':
            pass
        case _:
            bot.write(cmd)
            raise ValueError(f'Unknown pickup state: {active_state}')

    bot.write(cmd)
    states.append_row(
        rowdict={
            't_epoch': t,
            't_delta': t - states.last.t_epoch,
            't_elapsed': t - params.t0,
            'pickup_state': active_state,
            'state_elapsed': state_elapsed,
            'arm_feedback': sensors.manipulator_curr_preset.data,
            'gripper_feedback': sensors.gripper_curr_state.data,
            'arm_command': cmd.manipulator_presets,
            'gripper_command': cmd.gripper_closed,
            'linear_vel': cmd.linear_vel,
            'angular_vel': cmd.angular_vel,
        }
    )

    if next_state != active_state:
        params.state = next_state
        params.state_started = None


def main(log_file='fixed_position_pickup') -> None:
    """Connect, run one pickup sequence, save its CSV, and disconnect."""
    params = Params()
    states = State()
    bot = SmartBot(mode='real', drawing=False, smartbot_num=params.robot_number)

    try:
        bot.init(host=params.host, port=9090, yaml_path='default_conf.yml')
        params.t0 = time()
        logger.info('Starting fixed-position pickup; base remains stationary.')

        while params.state != 'DONE':
            start_t = time()
            loop_start = monotonic()
            step(bot, params, states)
            check_realtime(start_t=start_t)
            bot.spin()
            sleep(max(0.0, 1.0 / params.controller_rate - (monotonic() - loop_start)))

        step(bot, params, states)  # Log DONE and send the final base stop.
        logger.info('Pickup sequence complete. Check that the block is held securely.')
    except KeyboardInterrupt:
        logger.info('Pickup interrupted.')
    finally:
        # Preserve the last arm/gripper command: do not drop the block on exit.
        try:
            bot.write(Command(linear_vel=0.0, angular_vel=0.0))
        finally:
            try:
                bot.shutdown()
            finally:
                log_filename = f'{log_file}_{timestamp()}.csv'
                states.iloc[1:].to_csv(log_filename, index=False)
                logger.info(f'Saved {log_filename}')


if __name__ == '__main__':
    main()
