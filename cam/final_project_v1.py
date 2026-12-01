# steer_to_waypoint.py, here robot steers to waypoint adjusting the linear and rotational error.
import math
from time import monotonic, sleep, time

from smartbot_irl.data import State, list_sensor_columns, timestamp
from smartbot_irl.utils import SmartLogger, logging

from approach_block import ApproachBlock, ApproachParams
from follow_leader import Follow
from pickup_block import PickupBlock
from smartbot_irl import Command, SmartBot, SmartBotType
from student_plotting import setup_plotting

logger = SmartLogger(level=logging.WARN)  # Print statements, but better!


class Params:
    """Put static values in here (e.g. PID values)."""

    linear_gain = 0.1
    rotational_gain = 1
    heading_tol: float = 0.01  # rad (~0.5 deg) -- how close is "facing the waypoint"
    distance_tol: float = 0.4  # m -- how close is "at the waypoint"
    state: int = 0  # change depending on state
    closest_xy: list = [0.0, 0.0]  # closest block position
    align_flag: bool = False  # flag to indicate if robot is aligned with block
    target_id: int = 24


def step(
    bot: SmartBotType,
    params: Params,
    states: State,
    approach: ApproachBlock,
    pickup: PickupBlock,
    follow: Follow,
) -> None:
    """This is the main control loop for the robot. Code here should run in <50ms."""

    # Get info about previous timestep state.
    state_prev = states.last
    t_prev = state_prev.t_epoch  # Last timestamp (sec).

    # Create current state vector.
    t = time()
    state_now = {
        't_epoch': t,  # Seconds since Jan 1 1970.
        't_delta': t - t_prev,  # Seconds since last time step.
        't_elapsed': t - params.t0,  # Seconds since program start.
    }

    # Get sensor data.
    sensors = bot.read()
    sensors.imu

    # Do stuff with IMU data.
    logger.debug(sensors.imu)
    ax = sensors.imu.ax
    ay = sensors.imu.ay
    az = sensors.imu.az
    wz = sensors.imu.wz

    # Add new columns to our state vector.
    state_now['imu_ax'] = ax
    state_now['imu_ay'] = ay
    state_now['imu_az'] = az
    state_now['imu_wz'] = wz

    # Do stuff odom data.
    state_now['odom_x'] = sensors.odom.x
    state_now['odom_y'] = sensors.odom.y
    state_now['odom_yaw'] = sensors.odom.yaw

    ################################
    #     Your Code Here vvv    #
    ################################
    ## TODO LIST ##
    # Fix Gains For Smoother Travel (Always WIP)
    # Make robot drive backwards to block so that gripper is on the correct side (Done)
    # Decision Making based on closest Seen block (Kinda Done)
    # Find and set relative goal pos to block for good pickup
    # Add in pick up feature
    # After Pickup need to switch to follow mode via front cam

    ## Init something for command to catch if none is sent
    # Default to a stopped base. Preserve the complete Command returned by
    # each behavior, including pickup's arm and gripper commands.
    cmd = Command(linear_vel=0.0, angular_vel=0.0)
    behavior_status = ''
    active_state = params.state

    # Only search/select blocks during the initial search and drive.
    target = None
    if params.state in (0, 1):
        blocks = sensors.seen_blocks

        if blocks is not None:
            candidates = [
                pose
                for marker_id, pose in zip(blocks.marker_ids, blocks.poses)
                if marker_id == params.target_id
                and math.isfinite(pose.x)
                and math.isfinite(pose.y)
                and pose.x < 0.0
            ]

            if candidates:
                target = min(
                    candidates,
                    key=lambda pose: math.hypot(pose.x, pose.y),
                )

    match params.state:
        case 0:  # Search for a pickup block behind the robot.
            if target is not None:
                print('Found pickup block; driving toward it.')
                params.state = 1
            else:
                cmd.angular_vel = 0.2

        case 1:
            if target is None:
                print('Pickup block lost; returning to search.')
                params.state = 0

            else:
                distance = math.hypot(target.x, target.y)
                heading_error = math.atan2(-target.y, -target.x)

                # Align before handing off so Approach's capture check passes.
                if distance <= params.distance_tol and abs(heading_error) < 0.3:
                    print('Starting final approach.')
                    approach.start()
                    params.state = 2

                    # Capture using this cycle's sensor reading.
                    # Approach's CAPTURE stage returns a stopped command.
                    cmd, behavior_status = approach.update(sensors)

                    if behavior_status == 'FAILED':
                        print(f'Approach failed: {approach.reason}')
                        params.state = -1

                else:
                    if abs(heading_error) > params.heading_tol:
                        cmd.angular_vel = params.rotational_gain * heading_error

                    # Inside the handoff distance, rotate without reversing.
                    if distance > params.distance_tol and abs(heading_error) < 0.3:
                        cmd.linear_vel = -params.linear_gain * distance

        case 2:  # Final alignment and odometry approach.
            cmd, behavior_status = approach.update(sensors)

            if behavior_status == 'SUCCESS':
                print('Approach complete; starting pickup.')
                pickup.start()
                params.state = 3

            elif behavior_status == 'FAILED':
                print(f'Approach failed: {approach.reason}')
                params.state = -1

        case 3:  # Arm/gripper pickup sequence.
            cmd, behavior_status = pickup.update(sensors)

            if behavior_status == 'SUCCESS':
                print('Pickup sequence complete; starting following.')
                follow.start()
                params.state = 4

            elif behavior_status == 'FAILED':
                print('Pickup failed.')
                params.state = -1

        case 4:  # Follow continuously.
            cmd, behavior_status = follow.update(sensors)

            if behavior_status == 'FAILED':
                print(f'Following failed: {follow.reason}')
                params.state = -1

        case _:  # Failed or unexpected main state.
            params.state = -1

    if params.state == -1:
        cmd = Command(linear_vel=0.0, angular_vel=0.0)

    linear_vel = cmd.linear_vel
    angular_vel = cmd.angular_vel

    if linear_vel is None:
        linear_vel = 0.0

    if angular_vel is None:
        angular_vel = 0.0

    cmd.linear_vel = max(-1.0, min(1.0, linear_vel))
    cmd.angular_vel = max(-1, min(1, angular_vel))

    bot.write(cmd)

    state_now.update(
        {
            'main_state': active_state,
            'next_main_state': params.state,
            'behavior_status': behavior_status,
            'linear_vel': cmd.linear_vel,
            'angular_vel': cmd.angular_vel,
        }
    )

    # Update our `states` matrix by inserting our `state_now` vector.
    # state_now.update(sensors.flatten())
    states.append_row(rowdict=state_now)
    logger.info(f'\nState (t={state_now["t_elapsed"]}): {state_now}')


def main(log_file='gyro_relog') -> None:
    """Connect to smartbot, setup plots, save data. Then loop `step()` forever.

    Switch between the real and simulated robot here. Don't forget to make sure
    the IP and smartbot_num match!

    Parameters
    ----------
    log_file : str, optional
        Filename to save data as a CSV, by default 'smartlog'
    """

    #######################
    #   Robot Selection   #
    #######################

    # Connect to a real robot.
    bot = SmartBot(mode='real', drawing=True, smartbot_num=2)
    bot.init(host='192.168.33.2', port=9090, yaml_path='default_conf.yml')

    # Connect to a sim robot.
    # logger.info('Connecting to smartbot...')
    # bot = SmartBot(mode='sim', drawing=True, draw_region=((-10, 10), (-10, 10)), smartbot_num=3)
    # bot.init(drawing=True, smartbot_num=3)

    # Create empty parameter and state objects.
    states = State()  # This gets saved to a CSV.
    params = Params()  # We can access this later in step().
    approach = ApproachBlock(ApproachParams(marker_id=params.target_id))
    pickup = PickupBlock()
    follow = Follow()
    params.t0 = time()  # Record start time for this run (sec).

    # for resseting the origin
    bot.write(cmd=Command(reset_position=True))

    # Set up plotting.
    plot_manager = setup_plotting()
    plot_manager.start_plot_proc()

    # Print out what columns exist (There may be more added later!)
    logger.info(msg=f'State Columns: {list_sensor_columns()}')

    # Run the robot!
    #######################################
    try:
        while True:
            loop_start = monotonic()

            step(bot, params, states, approach, pickup, follow)
            bot.spin()

            plot_manager.update_queue(states.iloc[-1])

            if params.state == -1:
                print('Demo stopped because a behavior failed.')
                break

            # Match the standalone classes' 20 Hz control loop.
            sleep(max(0.0, 0.05 - (monotonic() - loop_start)))

    except KeyboardInterrupt:
        logger.info('User requesting shut down...')
    finally:
        bot.write(Command(linear_vel=0.0, angular_vel=0.0))
        # Save data to a CSV file and cleanup ros+matplotlib objects.
        log_filename = f'{log_file}_{timestamp()}.csv'
        states.to_csv(log_filename)
        # logger.info(f'Done saving to {log_filename}')
        plot_manager.stop_plot_proc()

        bot.shutdown()


if __name__ == '__main__':
    main()
