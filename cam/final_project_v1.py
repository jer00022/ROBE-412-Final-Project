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

    linear_gain = 0.225
    rotational_gain = 1
    heading_tol: float = 0.01  # rad (~0.5 deg) -- how close is "facing the waypoint"
    distance_tol: float = 0.6  # m -- how close is "at the waypoint"
    state: int = 0  # change depending on state
    closest_xy: list = [0.0, 0.0]  # closest block position
    align_flag: bool = False  # flag to indicate if robot is aligned with block
    target_id: int = 24

    block_dropout_hold: float = 0.30  # seconds
    block_last_seen: float | None = None
    block_last_linear: float = 0.0
    block_last_angular: float = 0.0

    spiral_speed: float = 0.05  # m/s
    spiral_start_radius: float = 0.10  # m
    spiral_max_radius: float = 0.30  # m
    spiral_growth: float = 0.015  # radius increase per second
    search_started: float | None = None

    verify_distance: float = 0.60  # m traveled after pickup
    verify_speed: float = 0.12  # m/s
    verify_wait: float = 0.75  # seconds watching the rear camera
    verify_start_xy: tuple[float, float] | None = None
    verify_yaw: float = 0.0
    verify_stopped_at: float | None = None

    verify_last_stamp: tuple[int, int] = (0, 0)
    verify_hit_frames: int = 0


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

    # Use the first detection immediately, including its steering command.
    if params.state == 0 and target is not None:
        params.search_started = None
        params.state = 1

    match params.state:
        case 0:
            now = monotonic()
            if params.search_started is None:
                params.search_started = now

            elapsed = now - params.search_started
            radius = min(
                params.spiral_max_radius,
                params.spiral_start_radius + params.spiral_growth * elapsed,
            )
            cmd.linear_vel = params.spiral_speed
            cmd.angular_vel = params.spiral_speed / radius

        case 1:
            now = monotonic()

            if target is None:
                last_seen = params.block_last_seen
                if last_seen is not None and now - last_seen < params.block_dropout_hold:
                    # Preserve the last arc and taper both speeds toward zero.
                    scale = 1.0 - (now - last_seen) / params.block_dropout_hold
                    cmd.linear_vel = params.block_last_linear * scale
                    cmd.angular_vel = params.block_last_angular * scale
                else:
                    params.block_last_seen = None
                    params.state = 0

            else:
                distance = math.hypot(target.x, target.y)
                heading_error = math.atan2(-target.y, -target.x)
                aligned = abs(heading_error) < 0.3

                if distance <= params.distance_tol and aligned:
                    approach.start()
                    cmd, behavior_status = approach.update(sensors)
                    params.block_last_seen = None

                    if behavior_status == 'FAILED':
                        print(f'Approach failed: {approach.reason}')
                        params.state = -1
                    else:
                        params.state = 2

                else:
                    turn = 0.0
                    speed = 0.0

                    if abs(heading_error) > params.heading_tol:
                        turn = params.rotational_gain * heading_error
                    if distance > params.distance_tol and aligned:
                        speed = -params.linear_gain * distance

                    cmd.linear_vel = speed
                    cmd.angular_vel = turn
                    params.block_last_seen = now
                    params.block_last_linear = speed
                    params.block_last_angular = turn

        case 2:  # Final alignment and odometry approach.
            previous_state = approach.state
            cmd, behavior_status = approach.update(sensors)
            if approach.state != previous_state:
                print(f'Approach: {previous_state} -> {approach.state}')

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
                print('Pickup sequence complete. Driving forward to check the block.')
                params.verify_start_xy = None
                params.verify_stopped_at = None
                params.state = 5

            elif behavior_status == 'FAILED':
                print('Pickup failed.')
                params.state = -1

        case 5:  # Drive clear, then check for a missed pickup.
            now = monotonic()
            odom = sensors.odom
            odom_ok = sensors.raw.odom is not None and all(
                math.isfinite(value) for value in (odom.x, odom.y, odom.yaw)
            )

            if params.verify_stopped_at is None:
                if odom_ok:
                    if params.verify_start_xy is None:
                        params.verify_start_xy = (odom.x, odom.y)
                        params.verify_yaw = odom.yaw

                    start_x, start_y = params.verify_start_xy
                    dx = odom.x - start_x
                    dy = odom.y - start_y

                    # Measure forward progress along the original heading.
                    progress = dx * math.cos(params.verify_yaw) + dy * math.sin(params.verify_yaw)

                    if progress >= params.verify_distance:
                        params.verify_stopped_at = now
                        params.verify_hit_frames = 0

                        # Skip the frame already present when the rover stops.
                        blocks = sensors.seen_blocks
                        params.verify_last_stamp = (
                            (blocks.stamp_sec, blocks.stamp_nanosec)
                            if blocks is not None
                            else (0, 0)
                        )
                    else:
                        yaw_error = params.verify_yaw - odom.yaw
                        yaw_error = math.atan2(math.sin(yaw_error), math.cos(yaw_error))
                        cmd.linear_vel = params.verify_speed
                        cmd.angular_vel = max(-0.25, min(0.25, yaw_error))

                # With missing odom, the default zero command pauses the drive.

            else:
                blocks = sensors.seen_blocks
                if blocks is not None:
                    stamp = (blocks.stamp_sec, blocks.stamp_nanosec)

                    if stamp > params.verify_last_stamp:
                        params.verify_last_stamp = stamp

                        rear_pickup_tag = any(
                            marker_id == params.target_id
                            and math.isfinite(pose.x)
                            and math.isfinite(pose.y)
                            and pose.x < 0.0
                            for marker_id, pose in zip(blocks.marker_ids, blocks.poses)
                        )

                        if rear_pickup_tag:
                            params.verify_hit_frames += 1

                if params.verify_hit_frames >= 2:
                    print('Pickup tag visible behind robot. Restarting pickup search.')
                    params.search_started = None
                    params.block_last_seen = None
                    params.block_last_linear = 0.0
                    params.block_last_angular = 0.0
                    params.state = 0

                elif now - params.verify_stopped_at >= params.verify_wait:
                    print('Rear check complete. Starting leader search.')
                    follow.start()
                    params.state = 4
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

    # Keep robot 2 stationary while wheel odometry measures gyro bias.
    bot.write(Command(linear_vel=0.0, angular_vel=0.0))
    sleep(0.5)

    bot.write(Command(remove_bias=True))
    print('Calibrating gyro. Keep robot 2 stationary for 6 seconds.')
    sleep(6.0)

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
