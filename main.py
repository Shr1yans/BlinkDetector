import cv2
import mediapipe as mp
import numpy as np
import time

#We now import from the unified tasks framework
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 1. Define path to the model file you downloaded
MODEL_PATH = "face_landmarker.task"



# 2. Configure the BaseOptions pointing to our model file
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)

#3. Build Landmarker Options
# We explicitly set VIDEO running mode and limit detection to 1 face

options = vision.FaceLandmarkerOptions(
    base_options=base_options, 
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1
)

# 4. Initialize our Face Landmarker detector instance
detector = vision.FaceLandmarker.create_from_options(options)

def calculate_ear(face_landmarks, eye_indices, img_w, img_h):
    # Extract raw pixel coordinates for the 6 landmark points
    coords = []
    for idx in eye_indices:
        lm = face_landmarks[idx]
        # Denormalize x and y by multiplying by width and height
        coords.append(np.array([lm.x * img_w, lm.y * img_h]))

    v1 = np.linalg.norm(coords[1]-coords[5])
    v2 = np.linalg.norm(coords[2]-coords[4])
    h = np.linalg.norm(coords[0]-coords[3])

    return (v1+v2)/(2.0*h)

LEFT_EYE = [362,385,387,263,373,380]
RIGHT_EYE = [33,160,158,133,153,144]
EAR_THRESHOLD = 0.22
CONSEC_FRAMES = 3
blink_counter = 0
frame_counter = 0

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open video capture device.")
    exit()

print("Webcam loop started. Press 'q' to quit.")
while cap.isOpened():
    success, frame = cap.read()
    if not success:
        if not success:
            print("Ignoring empty camera frame.")
            continue
        # 1. Flip the image horizontally for a natural selfie-view display
    frame = cv2.flip(frame, 1)
    # 1. Flip the image horizontally for a natural selfie-view display
    h,w, _ = frame.shape
    timestamp_ms = int(time.time() * 1000)

    # 3. Convert OpenCV BGR to RGB (MediaPipe expects RGB color channels)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # 4. Wrap the NumPy array inside MediaPipe's native Image object
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data = rgb_frame)

    
    # 5. Run ML Inference!
    # Because we're in VIDEO mode, we MUST pass the frame timestamp
    detection_result = detector.detect_for_video(mp_image, timestamp_ms)


    # --- LANDMARK PROCESSING WILL GO HERE ---
    # We will analyze detection_result in the next step
    if detection_result.face_landmarks:
        face_landmarks = detection_result.face_landmarks[0]

        left_ear = calculate_ear(face_landmarks,LEFT_EYE,w,h)
        right_ear = calculate_ear(face_landmarks,RIGHT_EYE,w,h)
        avg_ear = (left_ear+right_ear)/2.0

        if avg_ear < EAR_THRESHOLD:
            frame_counter+=1
        else:
            if frame_counter >= CONSEC_FRAMES:
                blink_counter += 1
            frame_counter = 0
        cv2.putText(frame,f"Blinks:{blink_counter}",(30,50),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
        cv2.putText(frame,f"EAR:{avg_ear:.2f}",(30,90),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
    # 6. Display the live preview window
    cv2.imshow("Blink Detector", frame)
    # Break the loop safely if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
detector.close()