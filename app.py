import cv2
import math
import mediapipe as mp
import numpy as np
import streamlit as st

# Suppress the protobuf warning about GetPrototype deprecation
import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='google.protobuf')

# Initialize Mediapipe Holistic and Hands
mp_drawing = mp.solutions.drawing_utils
mp_holistic = mp.solutions.holistic
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Calibration parameters
KNOWN_SHOULDER_WIDTH_CM = 40  # Average shoulder width (in cm) for a person standing 100 cm away
scale_factor = None           # Will be set during calibration

# Function to calculate distance between two points in 2D space
def calculate_distance(x1, y1, x2, y2):
    return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

# Streamlit UI setup
st.set_page_config(page_title="T-Shirt Size Predictor", layout="wide")
st.title("👕 T-Shirt Size Predictor")
st.write("This app predicts your t-shirt size based on shoulder width measurements. Please allow access to your webcam.")
st.write("Please keep your hands with palm open✋🏻🤚🏻, aligned with shoulders and at 5️⃣0️⃣-6️⃣0️⃣cm from the camera")

# Start webcam and processing loop
camera = cv2.VideoCapture(0)
if not camera.isOpened():
    st.error("Error: Could not open webcam.")
else:
    # Placeholder for the video feed
    frame_placeholder = st.empty()
    
    # Output text placeholders
    left_distance_placeholder = st.empty()
    right_distance_placeholder = st.empty()
    size_placeholder = st.empty()
    
    # Add a container for displaying the results
    result_container = st.container()
    
    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while True:
            ret, frame = camera.read()
            if not ret:
                st.error("Error: Failed to capture image")
                break

            frame = cv2.flip(frame, 1)  # Flip the frame horizontally
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            
            results_holistic = holistic.process(image)
            results_hands = hands.process(image)
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            estimated_distance_cm = None  # Initialize to None to avoid errors
            shoulder_distance_cm = None
            std_size = ""

            # Hand distance measurement (from index finger to pinky finger)
            if results_hands.multi_hand_landmarks:
                for hand_index, hand_landmarks in enumerate(results_hands.multi_hand_landmarks):
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    h, w, _ = frame.shape
                    x1, y1 = int(hand_landmarks.landmark[5].x * w), int(hand_landmarks.landmark[5].y * h)  # Index finger
                    x2, y2 = int(hand_landmarks.landmark[17].x * w), int(hand_landmarks.landmark[17].y * h)  # Pinky finger
                    pixel_distance = calculate_distance(x1, y1, x2, y2)

                    # Estimate distance in cm using the polynomial regression
                    A, B, C = np.polyfit([300, 245, 200, 170, 145, 130, 112, 103, 93, 87, 80, 75, 70, 67, 62, 59, 57],
                                         [20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100], 2)
                    estimated_distance_cm = A * pixel_distance ** 2 + B * pixel_distance + C

                    # Update the left or right hand distance output
                    if hand_index == 0:  # Left hand
                        left_distance_placeholder.markdown(f"<h3 style='color: #FF4500;'>Left Hand Distance: {int(estimated_distance_cm)} cm</h3>", unsafe_allow_html=True)
                    elif hand_index == 1:  # Right hand
                        right_distance_placeholder.markdown(f"<h3 style='color: #1E90FF;'>Right Hand Distance: {int(estimated_distance_cm)} cm</h3>", unsafe_allow_html=True)

            # Shoulder width detection (if the person is detected)
            if results_holistic.pose_landmarks:
                left_shoulder = results_holistic.pose_landmarks.landmark[mp_holistic.PoseLandmark.LEFT_SHOULDER]
                right_shoulder = results_holistic.pose_landmarks.landmark[mp_holistic.PoseLandmark.RIGHT_SHOULDER]
                h, w, _ = frame.shape
                left_shoulder_coords = (int(left_shoulder.x * w), int(left_shoulder.y * h))
                right_shoulder_coords = (int(right_shoulder.x * w), int(right_shoulder.y * h))
                shoulder_distance_px = calculate_distance(left_shoulder_coords[0], left_shoulder_coords[1], right_shoulder_coords[0], right_shoulder_coords[1])

                if scale_factor is None and estimated_distance_cm is not None and estimated_distance_cm > 0:
                    scale_factor = KNOWN_SHOULDER_WIDTH_CM / shoulder_distance_px

                if scale_factor is not None:
                    shoulder_distance_cm = shoulder_distance_px * scale_factor

                    # Determine standard size
                    if shoulder_distance_cm < 41:
                        std_size = "S"
                    elif shoulder_distance_cm < 43:
                        std_size = "M"
                    elif shoulder_distance_cm < 47:
                        std_size = "L"
                    elif shoulder_distance_cm < 51:
                        std_size = "XL"
                    elif shoulder_distance_cm < 55:
                        std_size = "XXL"
                    else:
                        std_size = "XXXL"

                    # Update size output
                    size_placeholder.markdown(f"<h2 style='color: #32CD32;'>Standard Size: {std_size} ({shoulder_distance_cm})</h2>", unsafe_allow_html=True)

                # Draw only the pose landmarks (excluding face)
                mp_drawing.draw_landmarks(frame, results_holistic.pose_landmarks, mp_holistic.POSE_CONNECTIONS)

            # Display the frame in the Streamlit app
            frame_placeholder.image(frame, channels="BGR")

# Release resources
camera.release()
