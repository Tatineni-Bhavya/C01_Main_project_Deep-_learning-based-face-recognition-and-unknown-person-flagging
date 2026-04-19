from flask import Flask, request, jsonify, render_template
import os
import numpy as np
from deepface import DeepFace
from database import collection
from scipy.spatial.distance import cosine
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
import csv

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads/"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

LOG_FILE = "activity_logs.csv"

def log_activity(activity_type, student_id=None, name=None, activity_status="Success", details=None, similarity_score=None):
    """
    Log activities to CSV file
    """
    try:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        file_exists = os.path.isfile(LOG_FILE)
        
        with open(LOG_FILE, "a", newline="") as csvfile:
            fieldnames = ["Timestamp", "Activity Type", "Student ID", "Name", "Status", "Similarity Score", "Details"]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            if not file_exists:
                writer.writeheader()
            
            writer.writerow({
                "Timestamp": timestamp,
                "Activity Type": activity_type,
                "Student ID": student_id or "N/A",
                "Name": name or "N/A",
                "Status": activity_status,
                "Similarity Score": similarity_score or "N/A",
                "Details": details or ""
            })
    except Exception as e:
        print(f"[ERROR] Failed to log activity: {e}")

def send_email_alert(recipient_email, person_name, student_id, match_score, match_time):
    try:
        sender_email = "bhavyatatineni22.6@gmail.com"
        sender_password = "cbrlfgnnkvkknkep"  # app password, no spaces

        subject = f"Face Match Alert - {person_name}"

        body = f"""
        <html>
            <body>
                <h2>Face Match Alert</h2>
                <p><strong>Person Name:</strong> {person_name}</p>
                <p><strong>Student ID:</strong> {student_id}</p>
                <p><strong>Match Score:</strong> {match_score}%</p>
                <p><strong>Match Time:</strong> {match_time}</p>
            </body>
        </html>
        """

        message = MIMEMultipart("alternative")
        message["From"] = sender_email
        message["To"] = recipient_email
        message["Subject"] = subject
        message.attach(MIMEText(body, "html"))

        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(sender_email, sender_password)
        server.send_message(message)
        server.quit()

        print("[INFO] Email alert sent successfully")
        return True

    except Exception as e:
        print(f"[ERROR] Failed to send email alert: {e}")
        return False


def send_no_match_alert(recipient_email, match_time, source="Image/Webcam"):
    """Send email alert when no face match is found."""
    try:
        sender_email = "bhavyatatineni22.6@gmail.com"
        sender_password = "cbrlfgnnkvkknkep"  # app password, no spaces

        subject = "Face Match Alert - No Match Found"

        body = f"""
        <html>
            <body>
                <h2>No Face Match Found</h2>
                <p><strong>Source:</strong> {source}</p>
                <p><strong>Time:</strong> {match_time}</p>
                <p>A face was detected but no matching person was found in the database.</p>
            </body>
        </html>
        """

        message = MIMEMultipart("alternative")
        message["From"] = sender_email
        message["To"] = recipient_email
        message["Subject"] = subject
        message.attach(MIMEText(body, "html"))

        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(sender_email, sender_password)
        server.send_message(message)
        server.quit()

        print("[INFO] No-match email alert sent successfully")
        return True

    except Exception as e:
        print(f"[ERROR] Failed to send no-match email alert: {e}")
        return False



def extract_face_embedding(image_path):
    try:
        analysis = DeepFace.analyze(img_path=image_path, actions=['emotion'], enforce_detection=False)
        if not analysis:
            print("[INFO] No face detected for emotion analysis.")
            return None, None
        dominant_emotion = analysis[0]['dominant_emotion']

        embedding = DeepFace.represent(img_path=image_path, model_name="Facenet", enforce_detection=False)[0]['embedding']
        return np.array(embedding) / np.linalg.norm(embedding), dominant_emotion
    except Exception as e:
        print(f"[ERROR] Face embedding and emotion extraction failed: {e}")
        import traceback
        traceback.print_exc()
        return None, None

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["GET"])
def upload_form():
    return render_template("upload.html")

@app.route("/upload", methods=["POST"])
def upload():
    webcam_image_data = request.form.get("webcam_image")
    file = request.files.get("image")

    if not file and not webcam_image_data:
        return render_template("upload.html", error="No image uploaded!")

    filename = None
    if webcam_image_data:
        try:
            import base64
            image_bytes = base64.b64decode(webcam_image_data)
            filename = os.path.join(app.config["UPLOAD_FOLDER"], "webcam_" + str(os.urandom(8).hex()) + ".jpeg")
            with open(filename, "wb") as f:
                f.write(image_bytes)
        except Exception as e:
            return render_template("upload.html", error=f"Failed to process webcam image: {e}")
    elif file and file.filename != "":
        filename = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(filename)

    if filename is None:
        return render_template("upload.html", error="No valid image provided.")

    required_fields = ["student_id", "name", "college_name", "department", "course", "year_of_study", "gender", "email_id", "contact_number", "state", "district", "address"]

    for field in required_fields:
        if field not in request.form or not request.form[field].strip():
            return render_template("upload.html", error=f"Missing required field: {field}")

    embedding, emotion = extract_face_embedding(filename)
    if embedding is None or emotion is None:
        # Log failed face detection
        log_activity(
            activity_type="Data Upload",
            student_id=request.form.get("student_id", "N/A"),
            name=request.form.get("name", "N/A"),
            activity_status="Failed",
            details="Face not detected or emotion could not be determined"
        )
        return render_template("upload.html", error="Face not detected or emotion could not be determined! Please ensure a clear face is visible in the image.")
    try:
        data = {
            "student_id": request.form["student_id"],
            "name": request.form["name"],
            "college_name": request.form["college_name"],
            "department": request.form["department"],
            "course": request.form["course"],
            "year_of_study": int(request.form["year_of_study"]),
            "gender": request.form["gender"],
            "email_id": request.form["email_id"],
            "contact_number": request.form["contact_number"],
            "state": request.form["state"],
            "district": request.form["district"],
            "address": request.form["address"],
            "image_path": filename,
            "face_embedding": embedding.tolist(),
            "emotion": emotion
        }
        collection.insert_one(data)
        
        # Log upload activity
        log_activity(
            activity_type="Data Upload",
            student_id=request.form["student_id"],
            name=request.form["name"],
            activity_status="Success",
            details=f"Emotion detected: {emotion}"
        )
        
        return render_template("upload.html", message="Data uploaded successfully!")
    except Exception as e:
        # Log upload error
        log_activity(
            activity_type="Data Upload",
            student_id=request.form.get("student_id", "N/A"),
            name=request.form.get("name", "N/A"),
            activity_status="Failed",
            details=f"Error: {str(e)}"
        )
        return render_template("upload.html", error=str(e))

@app.route("/match", methods=["GET"])
def match_form():
    return render_template("match.html")

@app.route("/match", methods=["POST"])
def match():
    file = request.files.get("image")
    webcam_image_data = request.form.get("webcam_image")
    video_file = request.files.get("video")

    filepath = None
    input_emotion = None # Initialize input_emotion

    if video_file and video_file.filename != "":
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], video_file.filename)
        video_file.save(filepath)
        
        known_persons_in_video = []
        import cv2

        cap = cv2.VideoCapture(filepath)
        if not cap.isOpened():
            os.remove(filepath)
            return render_template("match.html", error="Could not open video file.")

        frame_rate = cap.get(cv2.CAP_PROP_FPS)
        if frame_rate == 0: # Handle cases where frame_rate might be zero
            interval = 1 # Default to 1 frame per second if frame_rate is 0
        else:
            interval = int(frame_rate) # Process one frame per second
        
        frame_count = 0
        unique_known_ids = set() # To store unique student_ids of known persons

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % interval == 0:
                temp_frame_path = os.path.join(app.config["UPLOAD_FOLDER"], "temp_frame_" + str(os.urandom(8).hex()) + ".jpeg")
                cv2.imwrite(temp_frame_path, frame)

                embedding, emotion = extract_face_embedding(temp_frame_path)
                os.remove(temp_frame_path) # Clean up temporary frame file

                if embedding is not None:
                    for record in collection.find({}):
                        stored_embedding = np.array(record.get("face_embedding"))
                        if stored_embedding is None or len(stored_embedding) == 0:
                            continue
                        similarity_score = 1 - cosine(embedding, stored_embedding)
                        if similarity_score >= (int(request.form["match_score"]) / 100):
                            student_id = record.get("student_id", "Unknown")
                            if student_id not in unique_known_ids:
                                unique_known_ids.add(student_id)
                                known_persons_in_video.append({
                                    "name": record.get("name", "Unknown"),
                                    "student_id": student_id,
                                    "college_name": record.get("college_name", "Unknown"),
                                    "department": record.get("department", "Unknown"),
                                    "course": record.get("course", "Unknown"),
                                    "year_of_study": record.get("year_of_study", "Unknown"),
                                    "gender": record.get("gender", "Unknown"),
                                    "email_id": record.get("email_id", "Unknown"),
                                    "contact_number": record.get("contact_number", "Unknown"),
                                    "state": record.get("state", "Unknown"),
                                    "district": record.get("district", "Unknown"),
                                    "address": record.get("address", "Unknown"),
                                    "emotion": record.get("emotion", "Unknown"),
                                    "image_path": record.get("image_path", ""),
                                    "similarity_score": round(similarity_score * 100, 2)
                                })
                                
                                # Log video match activity
                                log_activity(
                                    activity_type="Video Match",
                                    student_id=student_id,
                                    name=record.get("name", "Unknown"),
                                    activity_status="Match Found",
                                    similarity_score=round(similarity_score * 100, 2),
                                    details=f"Emotion: {record.get('emotion', 'Unknown')}"
                                )
                                
                                # Send email alert for video match (disabled)
                                # send_email_alert(
                                #     recipient_email="bavyatatinenu0005@gmail.com",
                                #     person_name=record.get("name", "Unknown"),
                                #     student_id=student_id,
                                #     match_score=round(similarity_score * 100, 2),
                                #     match_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                                # )
            frame_count += 1
        cap.release()
        
        # Clean up temporary video file with error handling
        try:
            import gc
            gc.collect()  # Force garbage collection to release file handles
            os.remove(filepath)
        except PermissionError:
            # If file is still locked, try after a small delay
            import time
            time.sleep(0.5)
            try:
                os.remove(filepath)
            except Exception as cleanup_error:
                print(f"Warning: Could not delete temporary video file {filepath}: {cleanup_error}")

        if known_persons_in_video:
            match_status = "Known persons found in video."
            log_activity(
                activity_type="Video Match",
                activity_status="Completed",
                details=f"Found {len(known_persons_in_video)} known person(s) in video"
            )
            return render_template("match.html", matches=known_persons_in_video, match_status=match_status)
        else:
            match_status = "No known persons found in video."
            log_activity(
                activity_type="Video Match",
                activity_status="Completed",
                details="No known persons found in video"
            )
            # Send email alert for no match found (video)
            send_no_match_alert(
                recipient_email="bavyatatinenu0005@gmail.com",
                match_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                source="Video"
            )
            return render_template("match.html", match_status=match_status)

    # If no video file, proceed with image/webcam processing
    elif webcam_image_data:
        try:
            import base64
            image_bytes = base64.b64decode(webcam_image_data)
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], "webcam_match_" + str(os.urandom(8).hex()) + ".jpeg")
            with open(filepath, "wb") as f:
                f.write(image_bytes)
        except Exception as e:
            return render_template("match.html", error=f"Failed to process webcam image for match: {e}")
    elif file and file.filename != "":
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(filepath)

    if filepath is None:
        return render_template("match.html", error="No image or video provided for matching.")

    match_threshold = int(request.form["match_score"]) / 100
    input_embedding, input_emotion = extract_face_embedding(filepath)
    if input_embedding is None or input_emotion is None:
        # Log failed face detection in match
        log_activity(
            activity_type="Image/Webcam Match",
            activity_status="Failed",
            details="Face not detected or emotion could not be determined in provided image"
        )
        return render_template("match.html", error="Face not detected or emotion could not be determined in the provided image! Please ensure a clear face is visible.")

    matched_results = []

    gender_filter = request.form.get("gender")
    state_filter = request.form.get("state")
    query = {}

    if gender_filter:
        query["gender"] = gender_filter
    if state_filter:
        query["state"] = state_filter

    for record in collection.find(query):
        stored_embedding = np.array(record.get("face_embedding"))
        if stored_embedding is None or len(stored_embedding) == 0:
            continue

        similarity_score = 1 - cosine(input_embedding, stored_embedding)

        if similarity_score >= match_threshold:
            matched_data = {
                "student_id": record.get("student_id", "Unknown"),
                "name": record.get("name", "Unknown"),
                "college_name": record.get("college_name", "Unknown"),
                "department": record.get("department", "Unknown"),
                "course": record.get("course", "Unknown"),
                "year_of_study": record.get("year_of_study", "Unknown"),
                "gender": record.get("gender", "Unknown"),
                "email_id": record.get("email_id", "Unknown"),
                "contact_number": record.get("contact_number", "Unknown"),
                "state": record.get("state", "Unknown"),
                "district": record.get("district", "Unknown"),
                "address": record.get("address", "Unknown"),
                "emotion": record.get("emotion", "Unknown"),
                "image_path": record.get("image_path", ""),
                "similarity_score": round(similarity_score * 100, 2)
            }
            matched_results.append(matched_data)
            
            # Log image/webcam match activity
            log_activity(
                activity_type="Image/Webcam Match",
                student_id=record.get("student_id", "Unknown"),
                name=record.get("name", "Unknown"),
                activity_status="Match Found",
                similarity_score=round(similarity_score * 100, 2),
                details=f"Emotion: {record.get('emotion', 'Unknown')}"
            )
            
            # Send email alert for match (disabled)
            # send_email_alert(
            #     recipient_email="bavyatatinenu0005@gmail.com",
            #     person_name=record.get("name", "Unknown"),
            #     student_id=record.get("student_id", "Unknown"),
            #     match_score=round(similarity_score * 100, 2),
            #     match_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            # )

    matched_results.sort(key=lambda x: x["similarity_score"], reverse=True)

    if matched_results:
        match_status = "Person is known."
        log_activity(
            activity_type="Image/Webcam Match",
            activity_status="Completed",
            details=f"Found {len(matched_results)} match(es). Input emotion: {input_emotion}"
        )
    else:
        match_status = "Unknown person."
        log_activity(
            activity_type="Image/Webcam Match",
            activity_status="Completed",
            details=f"No matches found. Input emotion: {input_emotion}"
        )
        # Send email alert for no match found (image/webcam)
        send_no_match_alert(
            recipient_email="bavyatatinenu0005@gmail.com",
            match_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            source="Image/Webcam"
        )

    return render_template("match.html", matches=matched_results, match_status=match_status, input_emotion=input_emotion)

if __name__ == "__main__":
    app.run(debug=True)
