import cv2
import time
from pymavlink import mavutil

# Import your tracking logic from the other folders
from src.perception.line_tracker import LineTracker
from src.control.pid_controller import PIDController

class UnderwaterRobotController:
    def __init__(self, serial_port='/dev/ttyACM0', baudrate=115200):
        """
        Initializes hardware connections and control loops.
        - In BlueOS, the Pixhawk USB connection usually defaults to '/dev/ttyACM0'.
        - On a MacBook for testing without hardware, you can change this to a mock endpoint.
        """
        print("Connecting to Pixhawk 6x...")
        # Establish MAVLink communication connection
        self.master = mavutil.mavlink_connection(serial_port, baud=baudrate)
        self.master.wait_heartbeat()
        print("Pixhawk connected successfully!")

        # Initialize PID controllers
        # Adjust these tuning gains (Kp, Ki, Kd) during pool tests!
        self.lateral_pid = PIDController(kp=0.5, ki=0.0, kd=0.05)   # Controls sideways strafe
        self.heading_pid = PIDController(kp=0.01, ki=0.0, kd=0.002) # Controls yaw rotation

        # Initialize Tracker (Calibrated for the green line from earlier)
        self.tracker = LineTracker(hsv_lower=[35, 50, 50], hsv_upper=[85, 255, 255])

    def send_movement_command(self, forward_speed, strafe_speed, yaw_rate):
        """
        Sends standard MAVLink MANUAL_CONTROL packets to the Pixhawk.
        Inputs range from -1000 to 1000 (standard MAVLink scale):
        - forward_speed (x): Positive = Move Forward
        - strafe_speed (y): Positive = Move Right
        - yaw_rate (r): Positive = Rotate Clockwise
        """
        # Convert our clean -1.0 to 1.0 PID outputs into standard MAVLink -1000 to 1000 ranges
        x = int(forward_speed * 1000)
        y = int(strafe_speed * 1000)
        r = int(yaw_rate * 1000)
        
        # Send joystick style command to Pixhawk (z=500 holds neutral depth if configured)
        self.master.mav.manual_control_send(
            self.master.target_system,
            x,      # Forward/Backward
            y,      # Left/Right Strafe
            500,    # Vertical/Thrust (Neutral depth mapping)
            r,      # Yaw turning rate
            0       # Buttons bitmask
        )

    def run_mission(self, video_source=0):
        """
        The core operation loop. Reads video, tracks the line, 
        computes corrections, and adjusts physical thrusters.
        """
        # For BlueOS integration, replace '0' with your RTSP camera feed path:
        # "rtsp://127.0.0.1:8554/kvosd"
        cap = cv2.VideoCapture(video_source)
        
        print("Starting Autonomous Line Tracking Loop. Press 'q' to abort.")
        
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                # 1. Feed frame into your vision code
                lat_error, head_error, debug_frame = self.tracker.process_frame(frame)

                # 2. Feed visual errors into PID math engines
                # If line is to the right (lat_error > 0), strafe right
                strafe_cmd = self.lateral_pid.compute(lat_error)
                
                # If line is tilted clockwise (head_error > 0), turn clockwise
                yaw_cmd = self.heading_pid.compute(head_error)

                # 3. Maintain a constant forward cruising speed while tracing the line
                forward_cmd = 0.2  # 20% constant forward thruster override
                
                # If no line is seen, stop moving to prevent running away blindly
                if lat_error == 0.0 and head_error == 0.0:
                    forward_cmd, strafe_cmd, yaw_cmd = 0.0, 0.0, 0.0

                # 4. Transmit calculated vectors down to Pixhawk 6x hardware
                self.send_movement_command(forward_cmd, strafe_cmd, yaw_cmd)

                # Show real-time monitoring window
                cv2.imshow("Active Robot Navigation Feedback", debug_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        finally:
            # Safe Shutdown: Force all thrusters to stop before closing connections
            self.send_movement_command(0, 0, 0)
            cap.release()
            cv2.destroyAllWindows()
            print("Mission loop terminated safely. Thrusters neutralized.")

if __name__ == "__main__":
    # Local execution testing entry point
    # Change port name if using macOS virtual serial endpoints or real Pi lines
    robot = UnderwaterRobotController(serial_port='/dev/ttyACM0')
    robot.run_mission(video_source=0)