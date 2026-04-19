# Face Recognition and Image Matching System

This project is a Flask-based web application for:
- Face registration (upload and store user data with facial embeddings)
- Face matching (image, webcam capture, or video input)
- Unknown person flagging when no valid match is found
- Activity logging and optional email alerts

## 1. Prerequisites

Before running the project, ensure the following:
- Operating System: Windows
- Python: 3.8 or higher
- MongoDB Community Edition installed
- Active internet connection (DeepFace downloads pretrained models)
- Modern browser (Chrome or Firefox)

## 2. Project Setup

Open PowerShell and move to your project directory.

    cd C:\Users\bhavy\OneDrive\Desktop\ImageMatching_Final_project\ImageMatching

Create and activate a virtual environment:

    python -m venv venv
    .\venv\Scripts\activate

If venv already exists, only run the activation command.

## 3. Install Dependencies

Install required Python packages:

    pip install -r requirements.txt

If pip is outdated:

    python -m pip install --upgrade pip

This installs dependencies such as Flask, PyMongo, OpenCV, DeepFace, NumPy, and Pillow.

## 4. MongoDB Initialization

Default MongoDB connection settings used by the app:
- URI: mongodb://localhost:27017/
- Database: ImageMatching
- Collection: ImageIdentification

Start MongoDB service:

    net start MongoDB

If service mode is not configured, start manually:

    mongod --dbpath "C:\data\db"

Verify MongoDB shell access:

    mongosh

The database and collection are created automatically when needed.

## 5. Run the Flask App

Start the application:

    python app.py

Open in browser:
- http://127.0.0.1:5000/

The app runs in debug mode and reloads automatically on code changes.

## 6. Web Interface Pages

Main routes:
- / : Home page
- /upload : Upload/register face data
- /match : Perform face matching

## 7. Upload Workflow

On the /upload page, users can upload an image or capture from webcam, then provide details such as:
- Student ID
- Name
- College name
- Department
- Course
- Year of study
- Gender
- Email ID
- Contact number
- State
- District
- Address

Processing flow:
- Face is detected from input image
- Facial embeddings are extracted using DeepFace
- Dominant emotion is detected
- Data and embeddings are saved to MongoDB
- Activity is appended to activity_logs.csv

## 8. Match Workflow

On the /match page, input can be provided through:
- Image upload
- Webcam capture
- Video upload

Matching flow:
- Embeddings are extracted from input
- Compared against stored embeddings using cosine similarity
- Similarity threshold (match_score) decides valid matches
- Optional filters can be applied (for example, gender and state)
- For videos, approximately one frame per second is processed

Output includes:
- Matching records
- Similarity scores
- User details
- Detected emotions

## 9. Logging and Alerts

All activities are stored in activity_logs.csv with fields such as:
- Timestamp
- Activity type
- Student ID
- Name
- Status
- Similarity score
- Additional details

Email alerts:
- Sender credentials are currently hardcoded in app.py
- No-match alerts are active
- Match alert logic exists but is currently commented out

## 10. Set Up Mail Password (Gmail App Password)

Step 1: Enable 2-Step Verification
- Open https://myaccount.google.com/security
- Enable 2-Step Verification

Step 2: Create an App Password
- Open https://myaccount.google.com/apppasswords
- Select App: Mail
- Select Device: Other
- Generate the 16-character app password

Use this app password in your email configuration.

## 11. Stop the System

Stop Flask server:

    CTRL + C

Stop MongoDB service:

    net stop MongoDB

## Important Notes

- Application is currently configured with Flask debug mode enabled (debug=True)
- Default application port is 5000
- Consider moving email credentials to environment variables for security
