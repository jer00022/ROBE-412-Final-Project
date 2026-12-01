''' 
ROBE 412 Final Project 
Script for picking up the block.

Sequence:
    CLOSE->STOW->HOLD->BLOCK->OPEN->HOLD

Robot remains stationary. Success means timed sequence succesful, does not verify grasp.
A missed grasp is handled in other parts NOTE point to these other parts     
'''

from dataclasses import dataclass
from time import monotonic, sleep, time

from smartbot_irl import Command, SensorData, SmartBot
from smartbot_irl.data import State, timestamp

@dataclass 
class PickupParams:
    # all in seconds 
    close_time: float = 2.0
    stow_time: float = 3.0
    pause_time: float = 3.0
    lower_time: float = 3.0
    open_time: float = 1.5
    pickup_time: float  = 3.0

class PickupBlock:
    def __init__(self, params: PickupParams | None=None):
        self.params = params if params is not None else PickupParams()
        
        self.state: str = 'IDLE'
        self.status: str = 'IDLE'
        self.state_started: float | None = None

    def start(self):
        """ Start a new pickup or reset for another attempt """
        # SHould reset when aruco detected in taht camera gain NOTE TO SELF
        self.state = 'CLOSE'
        self.status = 'RUNNING'
        self.state_started = None

    def update(self, sensors):
        """ Return this cycle's command and execution status """
        cmd = Command(linear_vel=0.0, angular_vel=0.0)

        if self.status != 'RUNNING':
            return cmd, self.status
        
        now = monotonic()
        state_started = self.state_started
        entering = state_started is None

        if state_started is None: 
            state_started = now
            self.state_started = state_started
            print(f'Pickup: {self.state}')

        elapsed = now - state_started
        next_state = self.state

        match self.state:
            case 'CLOSE': # Make sure gripper is closed. 
                if entering:
                    cmd.gripper_closed = True

                if elapsed >= self.params.close_time:
                    next_state = 'STOW'

            case 'STOW': # Stow the arm 
                if entering:
                    cmd.manipulator_presets = 'STOW'

                if elapsed >= self.params.stow_time:
                    next_state = 'INTERMEDIATE'

            case 'INTERMEDIATE': # Hold so we dont hit the block
                if entering: 
                    cmd.manipulator_presets = 'HOLD'

                if elapsed >= self.params.pause_time:
                    next_state = 'LOWER'

            case 'LOWER': # Lower into the block
                if entering: 
                    cmd.manipulator_presets = 'BLOCK'

                if elapsed >= self.params.lower_time:
                    next_state = 'OPEN'

            case 'OPEN': # Open gripper
                if entering:
                    cmd.gripper_closed = False

                if elapsed >= self.params.open_time:
                    next_state = 'PICKUP'

            case 'PICKUP': # Pickup block 
                if entering:
                    cmd.manipulator_presets = 'HOLD'

                if elapsed >= self.params.pickup_time:
                    next_state = 'DONE'

            case _: # womp womp 
                print(f'Unknown pickup state: {self.state}')
                self.state = 'FAILED'
                self.status = 'FAILED'
                return cmd, self.status

        if next_state != self.state: 
            self.state = next_state
            self.state_started = None

            if self.state == 'DONE':
                self.status = 'SUCCESS'
                print('Pickup complete')

        return cmd, self.status

def main(log_file: str = 'pickup') -> None:
    """Run one pickup, for testing/tuning. """

    # Robot connection
    robot_number = 2
    host = '192.168.33.2'
    controller_rate = 20.0

    params = PickupParams()
    pickup = PickupBlock(params)

    states = State()
    bot = SmartBot(mode = 'real', drawing = False, smartbot_num = robot_number)

    t0 = time()
    previous_t = t0

    try:
        bot.init(
            host = host,
            port = 9090,
            yaml_path = 'default_conf.yml',
        )

        t0 = time()
        previous_t = t0

        print('Starting pickup')
        pickup.start()

        while True:
            loop_start = monotonic()
            t = time()

            sensors = bot.read()

            cmd, status = pickup.update(sensors)

            bot.write(cmd)
            bot.spin()

            if status in ('SUCCESS', 'FAILED'):
                break

            remaining = (1.0 / controller_rate - (monotonic() - loop_start))

            sleep(max(0.0, remaining))

    except KeyboardInterrupt:
        print('\nPickup interrupted')

    finally:
        bot.shutdown()

if __name__ == '__main__':
    main()


