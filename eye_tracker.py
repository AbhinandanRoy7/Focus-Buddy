import cv2
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=1)

cap = cv2.VideoCapture(0)

def iris_position_ratio(landmarks, eye_indices, iris_indices, img_w, img_h):
    """
    Calculate iris position ratios (horizontal and vertical) inside the eye region.
    Returns (x_ratio, y_ratio)
    """
    eye_pts = np.array([[landmarks[i].x * img_w, landmarks[i].y * img_h] for i in eye_indices], dtype=np.float32)
    iris_pts = np.array([[landmarks[i].x * img_w, landmarks[i].y * img_h] for i in iris_indices], dtype=np.float32)

    # Eye boundaries
    left, right = eye_pts[0], eye_pts[1]
    top, bottom = eye_pts[2], eye_pts[3]

    iris_center = iris_pts.mean(axis=0)

    x_ratio = (iris_center[0] - left[0]) / (right[0] - left[0])
    y_ratio = (iris_center[1] - top[1]) / (bottom[1] - top[1])
    return x_ratio, y_ratio


while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_h, img_w, _ = frame.shape

    results = face_mesh.process(rgb)

    focus_status = "No Face Detected"
    color = (255, 255, 255)

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark

        # Updated indices (corners and top/bottom for better stability)
        LEFT_EYE = [33, 133, 159, 145]    # left corner, right corner, top, bottom
        RIGHT_EYE = [362, 263, 386, 374]
        LEFT_IRIS = [474, 475, 476, 477]
        RIGHT_IRIS = [469, 470, 471, 472]

        left_x, left_y = iris_position_ratio(landmarks, LEFT_EYE, LEFT_IRIS, img_w, img_h)
        right_x, right_y = iris_position_ratio(landmarks, RIGHT_EYE, RIGHT_IRIS, img_w, img_h)

        # Average both eyes
        x_ratio = (left_x + right_x) / 2
        y_ratio = (left_y + right_y) / 2

        # Determine if looking straight
        # Slightly widened threshold range for stability
        if 0.35 < x_ratio < 0.65 and 0.35 < y_ratio < 0.65:
            focus_status = "Focused"
            color = (0, 255, 0)
        else:
            focus_status = "Not Focused"
            color = (0, 0, 255)

        cv2.putText(frame, f"Status: {focus_status}", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    cv2.imshow("Focus Buddy - Eye Tracker", frame)

    # Press 'q' to exit safely
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
