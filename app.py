from flask import Flask, render_template, request, jsonify, Response
import cv2
import sqlite3
import json
from datetime import datetime, timedelta
import threading
import time
import base64
import numpy as np
from attendance_system import AttendanceSystem
import os # Ensure os is imported globally
import re # Ensure re is imported globally
from collections import deque # Import deque for thread-safe queue

# Check if face recognition is available
try:
    import insightface
    import faiss
    import pickle
    FACE_RECOGNITION_AVAILABLE = True
except ImportError:
    FACE_RECOGNITION_AVAILABLE = False

print(f"[DEBUG] FACE_RECOGNITION_AVAILABLE: {FACE_RECOGNITION_AVAILABLE}")

app = Flask(__name__)

# Global variables for camera stream
camera = None
attendance_system = None
enrollment_system = None
streaming = False
stream_thread = None
frame_queue = deque(maxlen=1) # Queue to hold the latest frame for video streaming
stop_event = threading.Event() # Event to signal the streaming thread to stop
class WebEnrollmentSystem:
    
    def __init__(self):
        self.cap = None
        self.student_folder = None
        self.image_count = 0
        self.CAMERA_ROTATION = None
        self.is_capturing = False # New flag
        
    def start_capture(self, roll_number, student_name, video_source):
        """Start capture session for student enrollment"""
        
        # Sanitize folder name
        def sanitize_filename(name):
            return re.sub(r'[^a-zA-Z0-9_]', '', name.replace(' ', '_'))
        
        # Create folder structure
        folder_name = f"{roll_number}_{sanitize_filename(student_name)}"
        dataset_folder = 'student_dataset'
        self.student_folder = os.path.join(dataset_folder, folder_name)
        
        # Create directories
        os.makedirs(self.student_folder, exist_ok=True)
        
        # Count existing images
        self.image_count = len([f for f in os.listdir(self.student_folder) if f.endswith(('.jpg', '.jpeg', '.png'))])
        
        # Start camera
        # Start camera
        # Explicitly try CAP_DSHOW backend for Windows to avoid issues
        if video_source == 0:
            self.cap = cv2.VideoCapture(video_source, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(video_source)
        
        if self.cap.isOpened():
            print(f"[DEBUG] WebEnrollmentSystem: Camera opened successfully with source {video_source} (Backend: {'CAP_DSHOW' if video_source == 0 else 'Default'})")
            # Optimize camera settings
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            # Try setting a common codec
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
            time.sleep(0.5) # Add a small delay to allow camera to warm up
            
            # Set rotation based on camera type
            if isinstance(video_source, str) and "http" in video_source:
                self.CAMERA_ROTATION = cv2.ROTATE_90_COUNTERCLOCKWISE
            else:
                self.CAMERA_ROTATION = None
            
            self.is_capturing = True # Set flag to True
            return True
        return False
    
    def get_frame(self):
        """Get current frame for enrollment"""
        if not self.is_capturing or not self.cap or not self.cap.isOpened(): # Check flag
            print("[DEBUG] WebEnrollmentSystem: Camera not opened or not available, or capturing stopped.")
            return None
            
        ret, frame = self.cap.read()
        if not ret:
            print("[DEBUG] WebEnrollmentSystem: Failed to grab frame.")
            return None
            
        # Apply rotation if needed
        if self.CAMERA_ROTATION is not None:
            frame = cv2.rotate(frame, self.CAMERA_ROTATION)
            
        return frame
    
    def capture_image(self):
        """Capture and save current frame"""
        frame = self.get_frame()
        if frame is not None and self.student_folder:
            self.image_count += 1
            image_name = f"image_{self.image_count}.jpg"
            image_path = os.path.join(self.student_folder, image_name)
            cv2.imwrite(image_path, frame)
            return True, self.image_count
        return False, self.image_count
    
    def stop_capture(self):
        """Stop capture session"""
        self.is_capturing = False # Set flag to False
        if self.cap:
            try:
                self.cap.release()
            except Exception as e:
                print(f"[ERROR] Error releasing enrollment camera: {e}")
            finally:
                self.cap = None

class WebAttendanceSystem(AttendanceSystem):
    def __init__(self):
        super().__init__()
        self.current_frame = None
        self.recognitions = []
        self.is_running = False
        self.frame_count = 0
        self.process_every_n_frames = 5  # Process face recognition every 5th frame
        self.last_recognitions = []
        self.recognition_cooldown = {}  # Prevent spam recognition
        self.camera_start_time = None # New attribute to store camera start time
        self.is_capturing = False # New flag
        
    def start_camera(self, video_source):
        """Start camera for web streaming"""
        # Explicitly try CAP_DSHOW backend for Windows to avoid issues
        if video_source == 0:
            self.cap = cv2.VideoCapture(video_source, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(video_source)
        
        # Optimize camera settings for better performance
        if self.cap.isOpened():
            print(f"[DEBUG] WebAttendanceSystem: Camera opened successfully with source {video_source} (Backend: {'CAP_DSHOW' if video_source == 0 else 'Default'})")
            # Set buffer size to reduce lag
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            # Set FPS
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            # Try setting a common codec
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
            time.sleep(0.5) # Add a small delay to allow camera to warm up
            self.camera_start_time = datetime.now() # Set camera start time
        
        # Set rotation based on camera type
        if isinstance(video_source, str) and "http" in video_source:
            self.CAMERA_ROTATION = cv2.ROTATE_90_COUNTERCLOCKWISE
        else:
            self.CAMERA_ROTATION = None
            
        self.is_capturing = self.cap.isOpened() # Set flag to True if camera opened
        return self.is_capturing
    
    def get_frame(self):
        """Get current frame with optimized face recognition"""
        if not self.is_capturing or not hasattr(self, 'cap') or not self.cap.isOpened(): # Check flag
            print("[DEBUG] WebAttendanceSystem: Camera not opened or not available, or capturing stopped.")
            return None
            
        ret, frame = self.cap.read()
        if not ret:
            print("[DEBUG] WebAttendanceSystem: Failed to grab frame.")
            return None
            
        # Apply rotation if needed
        if self.CAMERA_ROTATION is not None:
            frame = cv2.rotate(frame, self.CAMERA_ROTATION)
            
            self.frame_count += 1
        
        # Only process face recognition every N frames to reduce lag
        if self.frame_count % self.process_every_n_frames == 0:
            # Determine current status based on camera start time
            current_status = "Late" # Default to Late
            if self.camera_start_time:
                elapsed_time = datetime.now() - self.camera_start_time
                if elapsed_time < timedelta(minutes=10):
                    current_status = "Present"
            
            # Recognize faces on smaller frame for speed
            small_frame = cv2.resize(frame, (320, 240))
            # Use the recognize_face method from the parent class
            recognitions = super().recognize_face(small_frame) 
            
            # Update last recognitions, converting float32 to float for JSON serialization
            self.last_recognitions = []
            for rec in recognitions:
                rec['confidence'] = float(rec['confidence']) # Convert float32 to float
                self.last_recognitions.append(rec)
            print(f"[DEBUG] WebAttendanceSystem.get_frame: Faces detected: {len(self.last_recognitions)}")
            
            current_time = time.time()
            for recognition in self.last_recognitions:
                name = recognition['name']
                if name != "Unknown" and (name not in self.recognition_cooldown or (current_time - self.recognition_cooldown[name]) > 10):
                    self.save_attendance(name, current_status)
                    self.recognition_cooldown[name] = current_time
        
        # Always draw the last known recognitions for smooth display
        display_frame = self.draw_recognitions(frame, self.last_recognitions, current_status)
            
        return display_frame
    
    # The recognize_face_optimized method is no longer needed as we are using the parent's recognize_face
    # The demo_face_detection method is also handled by the parent class
    
    def stop_camera(self):
        """Stop camera"""
        self.is_capturing = False # Set flag to False
        if hasattr(self, 'cap') and self.cap:
            try:
                self.cap.release()
            except Exception as e:
                print(f"[ERROR] Error releasing attendance camera: {e}")
            finally:
                self.cap = None
@app.route('/')
def index():
    """Main dashboard"""
    return render_template('index.html')

@app.route('/live')
def live():
    """Live attendance page"""
    return render_template('live.html')

@app.route('/reports')
def reports():
    """Reports page"""
    return render_template('reports.html')

@app.route('/enroll')
def enroll():
    """Student enrollment page"""
    return render_template('enroll.html')

@app.route('/api/camera/start', methods=['POST'])
def start_camera():
    """Start camera stream"""
    global attendance_system, streaming, stream_thread, frame_queue, stop_event
    
    data = request.get_json()
    camera_type = data.get('camera_type', '0')
    ip_address = data.get('ip_address', '192.168.29.28')
    
    # Ensure stop_event is cleared before starting a new stream
    stop_event.clear()
    
    # Determine video source
    if camera_type == '0':
        video_source = 0 # Changed from -1 to 0 for default camera
    else:
        video_source = f"http://{ip_address}:4747/video"
    
    try:
        attendance_system = WebAttendanceSystem()
        if attendance_system.start_camera(video_source):
            streaming = True
            # Clear the queue before starting
            frame_queue.clear()
            # Start the frame generation in a separate thread
            stream_thread = threading.Thread(target=generate_frames_background, daemon=True)
            stream_thread.start()
            print(f"[DEBUG] start_camera API: streaming set to {streaming}, stream_thread started.")
            return jsonify({'success': True, 'message': 'Camera started successfully'})
        else:
            print(f"[DEBUG] start_camera API: Failed to connect to camera, streaming is {streaming}")
            return jsonify({'success': False, 'message': 'Failed to connect to camera'})
    except Exception as e:
        print(f"[ERROR] Error in start_camera API: {e}") # Add debug print for exceptions
        return jsonify({'success': False, 'message': str(e)})

@app.route('/api/camera/stop', methods=['POST'])
def stop_camera():
    """Stop camera stream"""
    global attendance_system, streaming, stream_thread, stop_event
    
    streaming = False
    stop_event.set() # Signal the streaming thread to stop
    
    if stream_thread and stream_thread.is_alive():
        stream_thread.join(timeout=5) # Give thread a moment to stop
        if stream_thread.is_alive():
            print("[WARNING] Stream thread did not terminate gracefully.")
    
    if attendance_system:
        attendance_system.stop_camera()
        attendance_system = None
    
    print(f"[DEBUG] stop_camera API: streaming set to {streaming}, stream_thread stopped.")
    return jsonify({'success': True, 'message': 'Camera stopped successfully'}) # Ensure a consistent message

# This function will run in a separate thread
def generate_frames_background():
    global attendance_system, enrollment_system, streaming, frame_queue, stop_event
    
    print(f"[DEBUG] generate_frames_background: Function entered, streaming is {streaming}")
    while not stop_event.is_set(): # Loop while stop_event is not set
        frame = None
        
        # Get frame from active system
        # Check streaming flag as well, in case stop_event is not immediately set
        if not streaming:
            break
        if attendance_system:
            frame = attendance_system.get_frame()
        elif enrollment_system:
            frame = enrollment_system.get_frame()
            
        if frame is not None:
            # Resize frame for web streaming to reduce bandwidth
            height, width = frame.shape[:2]
            if width > 640:
                scale = 640 / width
                new_width = int(width * scale)
                new_height = int(height * scale)
                frame = cv2.resize(frame, (new_width, new_height))
            
            # Encode frame as JPEG with optimized quality
            encode_params = [cv2.IMWRITE_JPEG_QUALITY, 70]  # Reduce quality for speed
            ret, buffer = cv2.imencode('.jpg', frame, encode_params)
            if ret:
                frame_bytes = buffer.tobytes()
                # Put the latest frame into the queue
                if len(frame_queue) == frame_queue.maxlen:
                    frame_queue.popleft() # Remove oldest frame if queue is full
                frame_queue.append(frame_bytes)
                print("[DEBUG] generate_frames_background: Frame encoded and queued successfully.")
            else:
                print("[DEBUG] generate_frames_background: Failed to encode frame.")
        else:
            # If no frame is available, wait a bit to prevent busy-waiting
            time.sleep(0.01) # Small sleep to yield control
            print("[DEBUG] generate_frames_background: Frame is None, sleeping.")
    print("[DEBUG] generate_frames_background: Exiting loop.")

def generate_frames():
    """Generator function for video streaming route, pulls frames from queue"""
    global streaming, frame_queue
    
    print(f"[DEBUG] generate_frames (video_feed): Function entered, streaming is {streaming}")
    while streaming:
        if frame_queue:
            frame_bytes = frame_queue.popleft()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            # Explicitly flush the response to ensure immediate sending
            import sys
            sys.stdout.flush()
        else:
            # If no frames are available, wait a bit before checking again
            time.sleep(0.1)
    print("[DEBUG] generate_frames (video_feed): Exiting loop, streaming is False.")

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/attendance/today')
def get_today_attendance():
    """Get today's attendance summary"""
    conn = sqlite3.connect('attendance.db')
    cursor = conn.cursor()
    today = datetime.now().strftime("%Y-%m-%d")
    
    # Get summary
    cursor.execute("""
        SELECT status, COUNT(*) as count 
        FROM attendance 
        WHERE attendance_date = ? 
        GROUP BY status
    """, (today,))
    
    summary_data = cursor.fetchall()
    summary = {'Present': 0, 'Late': 0, 'Total': 0}
    
    for row in summary_data:
        summary[row[0]] = row[1]
        summary['Total'] += row[1]
    
    # Get detailed records
    cursor.execute("""
        SELECT student_name, timestamp, status 
        FROM attendance 
        WHERE attendance_date = ? 
        ORDER BY timestamp DESC
    """, (today,))
    
    records = []
    for row in cursor.fetchall():
        records.append({
            'name': row[0],
            'time': row[1],
            'status': row[2]
        })
    
    conn.close()
    
    return jsonify({
        'summary': summary,
        'records': records
    })

@app.route('/api/attendance/range')
def get_attendance_range():
    """Get attendance for date range"""
    start_date = request.args.get('start_date')
    end_date = request.args.get('end_date')
    
    if not start_date or not end_date:
        return jsonify({'error': 'Start date and end date required'}), 400
    
    conn = sqlite3.connect('attendance.db')
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT attendance_date, student_name, timestamp, status 
        FROM attendance 
        WHERE attendance_date BETWEEN ? AND ? 
        ORDER BY attendance_date DESC, timestamp DESC
    """, (start_date, end_date))
    
    records = []
    for row in cursor.fetchall():
        records.append({
            'date': row[0],
            'name': row[1],
            'time': row[2],
            'status': row[3]
        })
    
    conn.close()
    
    return jsonify({'records': records})

@app.route('/api/students')
def get_students():
    """Get list of enrolled students with their registration numbers"""
    try:
        import pickle
        with open('face_bank.pkl', 'rb') as f:
            face_bank = pickle.load(f)
        
        # Assuming face_bank['student_info'] is a list of dicts like [{'reg_no': '12', 'name': 'pp'}]
        student_info_list = face_bank.get('student_info', [])
        
        # Extract unique student names and their reg_no
        unique_students = {}
        for student in student_info_list:
            if student['name'] not in unique_students:
                unique_students[student['name']] = student['reg_no']
        
        # Format for display, e.g., "12 - pp"
        formatted_students = [f"{reg_no} - {name}" for name, reg_no in unique_students.items()]

        return jsonify({'students': formatted_students})
    except FileNotFoundError:
        return jsonify({'students': []})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/performance')
def get_performance():
    """Get system performance stats"""
    global attendance_system
    
    print(f"[DEBUG] API /api/performance called. attendance_system is {'not None' if attendance_system else 'None'}. FACE_RECOGNITION_AVAILABLE: {FACE_RECOGNITION_AVAILABLE}")
    
    if attendance_system:
        return jsonify({
            'frame_count': int(getattr(attendance_system, 'frame_count', 0)),
            'process_interval': int(getattr(attendance_system, 'process_every_n_frames', 5)),
            'face_recognition_available': FACE_RECOGNITION_AVAILABLE,
            'streaming': streaming,
            'last_recognitions': getattr(attendance_system, 'last_recognitions', []),
            'faces_detected': len(getattr(attendance_system, 'last_recognitions', []))
        })
    else:
        return jsonify({
            'frame_count': 0,
            'process_interval': 5,
            'face_recognition_available': FACE_RECOGNITION_AVAILABLE,
            'streaming': False,
            'last_recognitions': [],
            'faces_detected': 0
        })

@app.route('/api/face-events')
def get_face_events():
    """Get real-time face detection events"""
    global attendance_system
    
    if attendance_system and hasattr(attendance_system, 'last_recognitions'):
        events = []
        for recognition in attendance_system.last_recognitions:
            events.append({
                'name': recognition['name'],
                'confidence': float(recognition['confidence']), # Convert float32 to float
                'timestamp': datetime.now().isoformat(),
                'status': "Late" # Default status
            })
        
        # Determine current status based on camera start time for the API response
        if attendance_system.camera_start_time:
            elapsed_time = datetime.now() - attendance_system.camera_start_time
            if elapsed_time < timedelta(minutes=10):
                for event in events:
                    event['status'] = "Present"
        
        return jsonify({'events': events})
    else:
        return jsonify({'events': []})

@app.route('/api/enrollment/start', methods=['POST'])
def start_enrollment():
    """Start student enrollment session"""
    global enrollment_system, streaming, stream_thread, frame_queue, stop_event
    
    data = request.get_json()
    roll_number = data.get('roll_number')
    student_name = data.get('student_name')
    camera_type = data.get('camera_type', '0')
    ip_address = data.get('ip_address', '192.168.29.28')
    
    # Ensure stop_event is cleared before starting a new stream
    stop_event.clear()
    
    if not roll_number or not student_name:
        return jsonify({'success': False, 'message': 'Roll number and student name are required'})
    
    # Determine video source
    if camera_type == '0':
        video_source = 0 # Changed from -1 to 0 for default camera
    else:
        video_source = f"http://{ip_address}:4747/video"
    
    try:
        # Stop attendance system if running
        if streaming and attendance_system:
            attendance_system.stop_camera()
        
        enrollment_system = WebEnrollmentSystem()
        if enrollment_system.start_capture(roll_number, student_name, video_source):
            streaming = True
            # Clear the queue before starting
            frame_queue.clear()
            # Start the frame generation in a separate thread
            stream_thread = threading.Thread(target=generate_frames_background, daemon=True)
            stream_thread.start()
            print(f"[DEBUG] start_enrollment API: streaming set to {streaming}, stream_thread started.")
            return jsonify({
                'success': True, 
                'message': f'Enrollment started for {student_name}',
                'existing_count': enrollment_system.image_count
            })
        else:
            print(f"[DEBUG] start_enrollment API: Failed to connect to camera, streaming is {streaming}")
            return jsonify({'success': False, 'message': 'Failed to connect to camera'})
    except Exception as e:
        print(f"[ERROR] Error in start_enrollment API: {e}") # Add debug print for exceptions
        return jsonify({'success': False, 'message': str(e)})

@app.route('/api/enrollment/stop', methods=['POST'])
def stop_enrollment():
    """Stop enrollment session"""
    global enrollment_system, streaming, stream_thread, stop_event
    
    streaming = False
    stop_event.set() # Signal the streaming thread to stop
    
    if stream_thread and stream_thread.is_alive():
        stream_thread.join(timeout=1) # Give thread a moment to stop
        if stream_thread.is_alive():
            print("[WARNING] Enrollment stream thread did not terminate gracefully.")
            
    if enrollment_system:
        enrollment_system.stop_capture()
        count = enrollment_system.image_count
        enrollment_system = None
        return jsonify({'success': True, 'message': f'Enrollment stopped. {count} images captured.'})
    
    return jsonify({'success': True, 'message': 'Enrollment stopped successfully'}) # Ensure a consistent message

@app.route('/api/enrollment/capture', methods=['POST'])
def capture_enrollment_image():
    """Capture image for enrollment"""
    global enrollment_system
    
    if not enrollment_system:
        return jsonify({'success': False, 'message': 'Enrollment session not active'})
    
    success, count = enrollment_system.capture_image()
    if success:
        return jsonify({'success': True, 'message': f'Image captured successfully', 'count': count})
    else:
        return jsonify({'success': False, 'message': 'Failed to capture image'})

@app.route('/api/enrollment/rebuild', methods=['POST'])
def rebuild_face_bank():
    """Rebuild face bank with new enrollments"""
    try:
        import subprocess
        import os
        
        # Run the face bank creation script
        result = subprocess.run(['python', 'create_face_bank.py'], 
                              capture_output=True, text=True, cwd=os.getcwd())
        
        if result.returncode == 0:
            return jsonify({
                'success': True, 
                'message': 'Face bank rebuilt successfully! New students are now enrolled.'
            })
        else:
            return jsonify({
                'success': False, 
                'message': f'Error rebuilding face bank: {result.stderr}'
            })
    except Exception as e:
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})

if __name__ == '__main__':
    # Running with threaded=True to allow concurrent handling of requests and background streaming
    # This might resolve camera stopping issues by preventing the main thread from blocking.
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True, use_reloader=False)
