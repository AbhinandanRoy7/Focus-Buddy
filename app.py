from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import mediapipe as mp
import numpy as np
import threading
import time
import base64
from io import BytesIO
from PIL import Image
from tracker.screen_tracker import log_activity
import os
import sys


app = Flask(__name__)
CORS(app)

# Global variables for focus tracking
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=1)
cap = None
focus_status = "Not Started"
is_tracking = False
tracking_thread = None

# Intent-based chatbot setup (lazy initialization)
chatbot = None
def get_chatbot():
    global chatbot
    if chatbot is None:
        try:
            root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
            # Try both possible folder names
            chatbot_dir = os.path.join(root_dir, 'Intent-Based-Chatbot-master')
            if not os.path.exists(chatbot_dir):
                chatbot_dir = os.path.join(root_dir, 'Chatbot-using-Python-master')
            intents_path = os.path.join(chatbot_dir, 'intents.json')
            
            # Add chatbot directory to path for imports
            if chatbot_dir not in sys.path:
                sys.path.append(chatbot_dir)
            
            # Import the chatbot class
            from ai_chatbot import AIChatbot
            
            # Save current working directory
            original_cwd = os.getcwd()
            
            # Change to chatbot directory so model files are saved/loaded there
            # This ensures model files stay with the chatbot code
            os.chdir(chatbot_dir)
            
            try:
                # Initialize chatbot (will save/load model files in chatbot_dir)
                chatbot = AIChatbot(intents_file=intents_path)
            finally:
                # Restore original working directory
                os.chdir(original_cwd)
                
        except Exception as e:
            # Surface clear error for easier debugging
            raise RuntimeError(f"Failed to initialize AIChatbot: {e}")
    return chatbot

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

def focus_tracking_loop():
    global cap, focus_status, is_tracking
    
    if cap is None:
        cap = cv2.VideoCapture(0)
    
    while is_tracking:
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

        time.sleep(0.1)  # Small delay to prevent excessive CPU usage

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({"status": "healthy", "message": "Focus Buddy API is running"})

@app.route('/api/focus/start', methods=['POST'])
def start_focus_tracking():
    global is_tracking, tracking_thread, focus_status
    
    if is_tracking:
        return jsonify({"message": "Focus tracking is already running", "status": focus_status})
    
    is_tracking = True
    focus_status = "Starting..."
    tracking_thread = threading.Thread(target=focus_tracking_loop)
    tracking_thread.daemon = True
    tracking_thread.start()
    
    return jsonify({"message": "Focus tracking started", "status": focus_status})

@app.route('/api/focus/stop', methods=['POST'])
def stop_focus_tracking():
    global is_tracking, cap, focus_status
    
    is_tracking = False
    focus_status = "Stopped"
    
    if cap:
        cap.release()
        cap = None
    
    return jsonify({"message": "Focus tracking stopped", "status": focus_status})

@app.route('/api/focus/status', methods=['GET'])
def get_focus_status():
    return jsonify({
        "status": focus_status,
        "is_tracking": is_tracking,
        "message": "Focus status retrieved successfully"
    })

@app.route('/api/chatbot/message', methods=['POST'])
def chatbot_message():
    try:
        data = request.get_json(silent=True) or {}
        user_message = data.get('message', '').strip()
        if not user_message:
            return jsonify({"error": "Missing 'message' field"}), 400
        
        # Get chatbot instance (will initialize on first call)
        try:
            bot = get_chatbot()
        except Exception as e:
            return jsonify({
                "error": "Failed to initialize chatbot",
                "details": str(e),
                "reply": "I'm having trouble starting up. Please check the backend logs."
            }), 500
        
        # Process the message
        try:
            # Change to chatbot directory for processing (model files are there)
            original_cwd = os.getcwd()
            chatbot_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'Intent-Based-Chatbot-master'))
            if not os.path.exists(chatbot_dir):
                chatbot_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'Chatbot-using-Python-master'))
            
            try:
                os.chdir(chatbot_dir)
                reply = bot.process_input(user_message)
                # Try to also provide top intent & probability when possible
                try:
                    intents_list = bot.predict_class(user_message)
                    top = intents_list[0] if intents_list else None
                except Exception as e:
                    print(f"Error getting intent details: {e}")
                    top = None
            finally:
                os.chdir(original_cwd)
            
            # Ensure we have a reply
            if not reply or reply.strip() == "":
                reply = "I'm not sure how to respond to that. Could you try rephrasing?"
            
            return jsonify({
                "reply": reply,
                "intent": (top.get('intent') if top else None),
                "probability": (top.get('probability') if top else None)
            })
        except Exception as e:
            return jsonify({
                "error": "Failed to process message",
                "details": str(e),
                "reply": "I encountered an error processing your message. Please try again."
            }), 500
            
    except Exception as e:
        return jsonify({
            "error": "Internal server error",
            "details": str(e),
            "reply": "An unexpected error occurred. Please try again later."
        }), 500

@app.route('/api/focus/capture', methods=['GET'])
def capture_frame():
    global cap
    
    if not cap or not is_tracking:
        return jsonify({"error": "Camera not available or tracking not started"}), 400
    
    ret, frame = cap.read()
    if not ret:
        return jsonify({"error": "Failed to capture frame"}), 400
    
    # Convert frame to base64 for frontend display
    _, buffer = cv2.imencode('.jpg', frame)
    frame_base64 = base64.b64encode(buffer).decode('utf-8')
    
    return jsonify({
        "frame": frame_base64,
        "status": focus_status,
        "timestamp": time.time()    
    })

@app.route('/api/screen/start', methods=['POST'])
def start_screen_tracking():
    thread = threading.Thread(target=log_activity, daemon=True)
    thread.start()
    return jsonify({"message": "Screen tracking started"})

@app.route('/api/chatbot/test', methods=['GET'])
def test_chatbot():
    """Test endpoint to verify chatbot is working"""
    try:
        bot = get_chatbot()
        test_message = "Hello"
        reply = bot.process_input(test_message)
        return jsonify({
            "status": "working",
            "test_message": test_message,
            "reply": reply,
            "model_loaded": bot.model is not None,
            "num_classes": len(bot.classes) if hasattr(bot, 'classes') else 0,
            "num_words": len(bot.words) if hasattr(bot, 'words') else 0
        })
    except Exception as e:
        return jsonify({
            "status": "error",
            "error": str(e)
        }), 500

@app.route('/api/analytics/data', methods=['GET'])
def get_analytics_data():
    """Generate and return analytics data with ML-powered visualizations"""
    try:
        from analytics_generator import AnalyticsGenerator
        
        generator = AnalyticsGenerator()
        analytics = generator.generate_all_analytics()
        
        return jsonify(analytics)
    except Exception as e:
        return jsonify({
            "error": "Failed to generate analytics",
            "details": str(e)
        }), 500


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
