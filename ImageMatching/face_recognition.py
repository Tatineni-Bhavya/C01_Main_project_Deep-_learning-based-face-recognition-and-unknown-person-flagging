import cv2
import numpy as np
from deepface import DeepFace
from database import collection
from scipy.spatial.distance import cosine

def extract_face_embedding(image_path):
    try:
        embedding = DeepFace.represent(img_path=image_path, model_name="Facenet")[0]['embedding']
        embedding = np.array(embedding)
        return embedding / np.linalg.norm(embedding)
    except Exception as e:
        print(f"Error extracting embedding: {e}")
        return None
metrics = ["cosine", "euclidean", "euclidean_l2"]

def find_matching_image(input_image_path):
    input_embedding = extract_face_embedding(input_image_path)
    
    if input_embedding is None:
        return None, 0

    best_match = None
    highest_score = -1

    for record in collection.find():
        stored_embedding = np.array(record.get("face_embedding"))
        if stored_embedding is None or len(stored_embedding) == 0:
            continue  
        similarity_score = 1 - cosine(input_embedding, stored_embedding) 
        if similarity_score > highest_score:
            highest_score = similarity_score
            best_match = {
                "name": record.get("name", "Unknown"),
                "age": record.get("age", "Unknown"),
                "gender": record.get("gender", "Unknown"),
                "occupation": record.get("occupation", "Unknown"),
                "image_path": record.get("image_path", "")
            }

    if best_match and highest_score >= 0.5:
        input_image = cv2.imread(input_image_path)
        cv2.imshow("Input Image", input_image)
        matched_image_path = best_match["image_path"] 
        matched_image = cv2.imread(matched_image_path)

        if matched_image is not None:
            cv2.imshow(f"Matched Image - Score: {round(highest_score * 100, 2)}%", matched_image)
        else:
            print("Matched image file not found.")

        cv2.waitKey(0)
        cv2.destroyAllWindows()

    similarity_score = 1 - cosine(input_embedding, stored_embedding)

    input_embedding = extract_face_embedding(input_image_path)
    if input_embedding is None:
        return None, 0

    best_match = None
    highest_score = -1

    for record in collection.find():
        stored_embedding = np.array(record.get("face_embedding"))
        if stored_embedding is None or len(stored_embedding) == 0:
            continue

        stored_embedding = stored_embedding / np.linalg.norm(stored_embedding)  
        similarity_score = 1 - cosine(input_embedding, stored_embedding)

        if similarity_score > highest_score:
            highest_score = similarity_score
            best_match = {
                "name": record.get("name", "Unknown"),
                "age": record.get("age", "Unknown"),
                "gender": record.get("gender", "Unknown"),
                "occupation": record.get("occupation", "Unknown"),
                "image_path": record.get("image_path", "")
            }
    if best_match and highest_score >= 0.5:
        input_image = cv2.imread(input_image_path)
        cv2.imshow("Input Image", input_image)
        matched_image_path = best_match["image_path"] 
        matched_image = cv2.imread(matched_image_path)

        if matched_image is not None:
            cv2.imshow(f"Matched Image - Score: {round(highest_score * 100, 2)}%", matched_image)
        else:
            print("Matched image file not found.")

        cv2.waitKey(0)
        cv2.destroyAllWindows()

    else:
        print("No matching image found.")
