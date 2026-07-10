import time

class PIDController:
    def __init__(self, kp, ki, kd, setpoint=0.0):
        """
        Standard PID algorithm for smoothing out robotic movements.
        """
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.setpoint = setpoint
        
        self.prev_error = 0.0
        self.integral = 0.0
        self.prev_time = time.time()

    def compute(self, current_value):
        """
        Calculates the output based on current system state.
        Returns a control value typically used to scale motor inputs.
        """
        current_time = time.time()
        dt = current_time - self.prev_time
        if dt <= 0.0:
            dt = 1e-3  # Prevent division by zero errors
            
        # Calculate errors
        error = self.setpoint - current_value
        
        # Proportional, Integral, and Derivative Math
        p_term = self.kp * error
        self.integral += error * dt
        i_term = self.ki * self.integral
        d_term = self.kd * ((error - self.prev_error) / dt)
        
        # Save historical values for next iteration
        self.prev_error = error
        self.prev_time = current_time
        
        # Total output
        output = p_term + i_term + d_term
        
        # Clamp output between -1.0 and 1.0 to map cleanly to thrust levels
        return max(-1.0, min(1.0, output))

    def reset(self):
        """Resets the integral memory to prevent windup when changing tracking targets."""
        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_time = time.time()