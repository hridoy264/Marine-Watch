import cv2
import numpy as np

class LineTracker:
    def __init__(self, hsv_lower=[20, 100, 100], hsv_upper=[30, 255, 255]):
        """
        Initializes the line tracker with default HSV boundaries.
        Default values here are targeted for a bright yellow line.
        """
        self.hsv_lower = np.array(hsv_lower, dtype=np.uint8)
        self.hsv_upper = np.array(hsv_upper, dtype=np.uint8)
        
    def set_hsv_boundaries(self, lower, upper):
        """Allows dynamic updates to thresholds if water conditions change."""
        self.hsv_lower = np.array(lower, dtype=np.uint8)
        self.hsv_upper = np.array(upper, dtype=np.uint8)

    def process_frame(self, frame):
        """
        Processes a single frame to track an underwater line.
        Returns:
            - lateral_error: float normalized between -1.0 (far left) and 1.0 (far right)
            - heading_error: float angle in degrees (-90 to 90) representing line tilt
            - processed_frame: image frame with tracking overlay drawn on top
        """
        if frame is None:
            return 0.0, 0.0, None
            
        height, width = frame.shape[:2]
        frame_center_x = width // 2
        
        # 1. Clean noise and change color space
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        
        # 2. Apply mask to capture target color
        mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
        
        # Optional: Clean up tiny floating particles in water using morphological closing
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # 3. Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Defaults if no line is detected
        lateral_error = 0.0
        heading_error = 0.0
        output_frame = frame.copy()
        
        if contours:
            # Assume the largest mask blob is the tracking line
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Ignore tiny reflections/noise blobs
            if cv2.contourArea(largest_contour) > 500:
                # Calculate the centroid (center of mass) of the line
                M = cv2.moments(largest_contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    
                    # Compute Lateral Error: normalized deviation from frame center (-1.0 to 1.0)
                    lateral_error = (cx - frame_center_x) / (width / 2.0)
                    
                    # Compute Heading Error: Fit a bounding box to see the line's angular tilt
                    rect = cv2.minAreaRect(largest_contour)
                    box = cv2.boxPoints(rect)
                    box = box.astype(int)
                    
                    # Get the rotation angle from the minAreaRect bounding box
                    angle = rect[2]
                    # Adjust OpenCV's specific box angle convention to standard orientation
                    if rect[1][0] < rect[1][1]:
                        heading_error = angle
                    else:
                        heading_error = angle - 90 if angle > 0 else angle + 90
                        
                    # 4. Draw visual indicators for your team during pool testing
                    cv2.drawContours(output_frame, [box], 0, (0, 0, 255), 2)  # Red bounding box
                    cv2.circle(output_frame, (cx, cy), 7, (255, 0, 0), -1)    # Blue centroid point
                    cv2.line(output_frame, (frame_center_x, 0), (frame_center_x, height), (0, 255, 0), 1) # Center line
                    
                    # Display metrics on screen
                    cv2.putText(output_frame, f"Lat Error: {lateral_error:.2f}", (10, 30), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    cv2.putText(output_frame, f"Head Error: {heading_error:.1f} deg", (10, 60), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                                
        return lateral_error, heading_error, output_frame

# --- Local Test Harness ---
if __name__ == "__main__":
    # This block allows a teammate to run the script standalone to test a camera feed locally
    cap = cv2.VideoCapture(0) # In BlueOS, your USB camera stream will typically be fetched via RTSP instead
    tracker = LineTracker()
    
    print("Press 'q' to exit the line tracking test.")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        lat_err, head_err, debug_img = tracker.process_frame(frame)
        
        cv2.imshow("Underwater Line Tracking Output", debug_img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()