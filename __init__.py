# Import OpenCV for computer vision operations (video capture, image processing, drawing)
import cv2
# Import MediaPipe for face detection and landmark tracking
import mediapipe as mp
# Import NumPy for array operations
import numpy as np
# Import time for timestamp operations (blink cooldown)
import time
# Import Pygame for window management and display
import pygame
# Import OpenTelemetry for application tracing/monitoring
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, ConsoleSpanExporter
# Import sys for system operations (exit)
import sys

# Story lines displayed sequentially as user blinks
STORY = [
    "You wake up in a mysterious room...",
    "And a door appears in front of you.",
    "Blink to open the door....",
    "You see a bright light...",
    "Blink to walk toward the light...",
    "You find yourself outside, free!",
    "The End."
]

class EyeBlinkStory:
    """Manages the interactive story and blink detection state"""
    
    def __init__(self):
        # Current index in the story list
        self.idx = 0
        # Timestamp (in seconds) of the last detected blink (set via time.time())
        self.last_blink = 0
        # Minimum seconds between blinks (prevents multiple triggers)
        self.blink_cooldown = 1.0

    def next_line(self):
        # Advance to the next story line if not at the end
        if self.idx < len(STORY) - 1:
            self.idx += 1

    def detect_blink(self, face_landmarks):
        # For demo: use mouth open as blink (replace with real blink detection)
        # Check if face landmarks are available
        if not face_landmarks:
            return False
        # Get upper lip landmark (MediaPipe landmark index 13)
        upper_lip = face_landmarks.landmark[13]
        # Get lower lip landmark (MediaPipe landmark index 14)
        lower_lip = face_landmarks.landmark[14]
        # Detect mouth opening: if vertical distance > threshold, mouth is open
        return abs(upper_lip.y - lower_lip.y) > 0.05

    def draw(self, frame):
        # Draw current story line in white at position (80, 100)
        # OpenCV uses BGR format: (255, 255, 255) = (Blue=255, Green=255, Red=255) = White
        cv2.putText(frame, STORY[self.idx], (80, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        # Draw instructions in yellow at position (50, 150)
        # BGR format: (0, 255, 255) = (Blue=255, Green=0, Red=0) = Blue
        cv2.putText(frame, "Blink  to continue... (mouth open for demo)", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        # Draw quit message in white at position (50, 180)
        # BGR format: (255, 255, 255) = (Blue=255, Green=255, Red=255) = White
        cv2.putText(frame, "Press q to quit", (50, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

# Set up OpenTelemetry tracing for monitoring application performance
# Initialize the tracer provider (manages tracers)
trace.set_tracer_provider(TracerProvider())
# Get a tracer instance for this module
tracer = trace.get_tracer(__name__)
# Create a span processor that exports spans to console
span_processor = SimpleSpanProcessor(ConsoleSpanExporter())
# Add the processor to export spans
trace.get_tracer_provider().add_span_processor(span_processor)

def main():
    """Main application loop: captures video, detects blinks, displays story"""
    
    # Access MediaPipe face mesh solution
    mp_face_mesh = mp.solutions.face_mesh
    # Initialize face mesh detector with confidence thresholds
    face_mesh = mp_face_mesh.FaceMesh(min_detection_confidence=0.7, min_tracking_confidence=0.5)
    # Get MediaPipe drawing utilities for visualizing landmarks
    mp_draw = mp.solutions.drawing_utils
    
    # Create game instance to manage story state
    game = EyeBlinkStory()
    
    # Open webcam (0 = default camera)
    cap = cv2.VideoCapture(0)
    # Define window dimensions
    WIDTH, HEIGHT = 960, 720
    
    # Initialize Pygame
    pygame.init()
    # Create Pygame window with specified dimensions
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    # Set window title
    pygame.display.set_caption("Eye Blink Story (CV+Pygame)")
    # Create clock to control frame rate
    clock = pygame.time.Clock()
    
    # Start OpenTelemetry tracing session
    with tracer.start_as_current_span("eyeblinkstory_session"):
        running = True
        # Main application loop
        while running:
            # Read frame from webcam (ret = success flag, frame = image data)
            ret, frame = cap.read()
            # Exit loop if frame capture fails
            if not ret:
                break
            
            # Flip frame horizontally for mirror effect (1 = horizontal flip)
            frame = cv2.flip(frame, 1)
            # Resize frame to window dimensions
            frame = cv2.resize(frame, (WIDTH, HEIGHT))
            # Convert BGR (OpenCV default) to RGB (MediaPipe requires RGB)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Process frame with MediaPipe to detect face landmarks
            results = face_mesh.process(rgb)
            # Initialize blink detection flag
            blink = False
            # Check if any faces were detected
            if results.multi_face_landmarks:
                # Get landmarks of the first detected face
                face_landmarks = results.multi_face_landmarks[0]
                # Draw face mesh contours on frame for visualization
                mp_draw.draw_landmarks(frame, face_landmarks, mp_face_mesh.FACEMESH_CONTOURS)
                # Detect if user blinked (or opened mouth in demo)
                blink = game.detect_blink(face_landmarks)
            # Check if blink detected and cooldown period has passed
            # time.time() returns current time in seconds, difference gives elapsed seconds
            if blink and time.time() - game.last_blink > game.blink_cooldown:
                # Track blink event with OpenTelemetry
                with tracer.start_as_current_span("blink_advance"):
                    # Advance to next story line
                    game.next_line()
                # Update timestamp of last blink (time.time() returns seconds)
                game.last_blink = time.time()
            # Draw story text and instructions on frame
            game.draw(frame)
            
            # --- Pygame Event Handling ---
            # Process all Pygame events (window close, keypress, etc.)
            for event in pygame.event.get():
                # Handle window close button click
                if event.type == pygame.QUIT:
                    running = False
                # Handle keyboard key press
                elif event.type == pygame.KEYDOWN:
                    # Exit if 'q' key is pressed
                    if event.key == pygame.K_q:
                        running = False
            
            # --- Pygame Rendering ---
            # Convert frame back to RGB format (after drawing operations)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Swap axes: convert from (height, width, channels) to (width, height, channels)
            # Pygame surfarray expects (W, H, 3) format
            frame_rgb_swapped = np.swapaxes(frame_rgb, 0, 1)
            # Convert numpy array to Pygame surface
            surf = pygame.surfarray.make_surface(frame_rgb_swapped)
            # Draw surface onto screen at position (0, 0)
            screen.blit(surf, (0, 0))
            # Update display to show the frame
            pygame.display.flip()
            # Limit to 30 frames per second
            clock.tick(30)
    
    # Release webcam resource
    cap.release()
    # Quit Pygame
    pygame.quit()
    # Exit program
    sys.exit()

# Entry point: run main() only if script is executed directly (not imported)
if __name__ == "__main__":
    main() 