import cv2
import numpy as np
import os
import pickle
from PIL import Image
import streamlit as st
from deepface import DeepFace
from deepface.detectors import OpenCvDetector, MtcnnDetector
from deepface.commons import functions
import tensorflow as tf
from sklearn.metrics.pairwise import cosine_similarity
import warnings

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')

class FaceRecognitionSystem:
    def __init__(self):
        self.known_face_embeddings = []
        self.known_face_names = []
        self.faces_dir = "data/faces"
        self.images_dir = "data/images"
        
        # DeepFace configuration
        self.model_name = "Facenet512"  # Options: VGG-Face, Facenet, Facenet512, OpenFace, DeepFace, DeepID, ArcFace, Dlib, SFace
        self.detector_backend = "opencv"  # Options: opencv, ssd, dlib, mtcnn, retinaface, mediapipe
        self.similarity_threshold = 0.4  # Cosine similarity threshold for face matching
        
        # Create directories if they don't exist
        os.makedirs(self.faces_dir, exist_ok=True)
        os.makedirs(self.images_dir, exist_ok=True)
        
        # Initialize model (this will download the model if not present)
        self._initialize_model()
        
        # Load existing face embeddings
        self.load_known_faces()
    
    def _initialize_model(self):
        """Initialize DeepFace model"""
        try:
            with st.spinner("🔧 Initializing face recognition model..."):
                # Pre-load the model by running a dummy prediction
                dummy_img = np.ones((224, 224, 3), dtype=np.uint8)
                DeepFace.represent(
                    dummy_img, 
                    model_name=self.model_name, 
                    detector_backend=self.detector_backend,
                    enforce_detection=False
                )
                st.success("✅ Face recognition model loaded successfully!")
        except Exception as e:
            st.warning(f"⚠️ Model initialization warning: {str(e)}")
    
    def load_known_faces(self):
        """Load all saved face embeddings from disk"""
        self.known_face_embeddings = []
        self.known_face_names = []
        
        if os.path.exists(self.faces_dir):
            for filename in os.listdir(self.faces_dir):
                if filename.endswith('.pkl'):
                    name = filename[:-4]  # Remove .pkl extension
                    filepath = os.path.join(self.faces_dir, filename)
                    
                    try:
                        with open(filepath, 'rb') as f:
                            embedding = pickle.load(f)
                            self.known_face_embeddings.append(embedding)
                            self.known_face_names.append(name)
                    except Exception as e:
                        st.error(f"Error loading face embedding for {name}: {str(e)}")
    
    def extract_face_embedding(self, image):
        """Extract face embedding using DeepFace"""
        try:
            # Convert PIL image to numpy array if needed
            if isinstance(image, Image.Image):
                image = np.array(image)
            
            # Ensure image is in RGB format
            if len(image.shape) == 3 and image.shape[2] == 3:
                # OpenCV uses BGR, convert to RGB for DeepFace
                if image.dtype == np.uint8:
                    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                else:
                    image_rgb = image
            else:
                image_rgb = image
            
            # Extract face embedding using DeepFace
            embeddings = DeepFace.represent(
                img_path=image_rgb,
                model_name=self.model_name,
                detector_backend=self.detector_backend,
                enforce_detection=True,
                align=True
            )
            
            # DeepFace returns a list of embeddings (one per detected face)
            if len(embeddings) == 0:
                return None, "No face detected in the image"
            
            if len(embeddings) > 1:
                return None, "Multiple faces detected. Please use an image with only one face"
            
            # Get the embedding (it's a dict with 'embedding' key)
            embedding = embeddings[0]['embedding']
            
            return np.array(embedding), "Face embedding extracted successfully"
            
        except Exception as e:
            return None, f"Error extracting face embedding: {str(e)}"
    
    def register_face(self, name, image):
        """Register a new face with the given name"""
        try:
            # Extract face embedding
            embedding, message = self.extract_face_embedding(image)
            
            if embedding is None:
                return False, message
            
            # Save the face embedding
            embedding_path = os.path.join(self.faces_dir, f"{name}.pkl")
            with open(embedding_path, 'wb') as f:
                pickle.dump(embedding, f)
            
            # Save the original image
            image_path = os.path.join(self.images_dir, f"{name}.jpg")
            if isinstance(image, np.ndarray):
                # Convert RGB to BGR for saving with OpenCV
                if len(image.shape) == 3:
                    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(image_path, image_bgr)
                else:
                    cv2.imwrite(image_path, image)
            elif isinstance(image, Image.Image):
                image.save(image_path)
            
            # Reload known faces to include the new one
            self.load_known_faces()
            
            return True, f"Successfully registered {name}"
            
        except Exception as e:
            return False, f"Error registering face: {str(e)}"
    
    def recognize_faces(self, image):
        """Recognize faces in the given image using DeepFace"""
        try:
            # Convert PIL image to numpy array if needed
            if isinstance(image, Image.Image):
                image = np.array(image)
            
            # Ensure image is in correct format
            if len(image.shape) == 3 and image.shape[2] == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image
            
            # First, detect faces to get their locations
            face_locations = self.detect_faces(image_rgb)
            
            if not face_locations:
                return [], []
            
            # Extract embeddings for detected faces
            try:
                embeddings = DeepFace.represent(
                    img_path=image_rgb,
                    model_name=self.model_name,
                    detector_backend=self.detector_backend,
                    enforce_detection=False,
                    align=True
                )
            except:
                return face_locations, [("Unknown", 0.0) for _ in face_locations]
            
            recognized_names = []
            
            for embedding_data in embeddings:
                if len(self.known_face_embeddings) == 0:
                    recognized_names.append(("Unknown", 0.0))
                    continue
                
                current_embedding = np.array(embedding_data['embedding']).reshape(1, -1)
                
                # Calculate similarities with all known faces
                similarities = []
                for known_embedding in self.known_face_embeddings:
                    known_embedding = np.array(known_embedding).reshape(1, -1)
                    similarity = cosine_similarity(current_embedding, known_embedding)[0][0]
                    similarities.append(similarity)
                
                # Find the best match
                max_similarity_idx = np.argmax(similarities)
                max_similarity = similarities[max_similarity_idx]
                
                if max_similarity > self.similarity_threshold:
                    name = self.known_face_names[max_similarity_idx]
                    confidence = max_similarity
                    recognized_names.append((name, confidence))
                else:
                    recognized_names.append(("Unknown", max_similarity))
            
            return face_locations, recognized_names
            
        except Exception as e:
            st.error(f"Error in face recognition: {str(e)}")
            return [], []
    
    def detect_faces(self, image):
        """Detect face locations in the image using OpenCV"""
        try:
            # Convert to grayscale for face detection
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                gray = image
            
            # Use OpenCV's Haar Cascade for face detection
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            
            # Detect faces
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            
            # Convert OpenCV format (x, y, w, h) to our format (top, right, bottom, left)
            face_locations = []
            for (x, y, w, h) in faces:
                top = y
                right = x + w
                bottom = y + h
                left = x
                face_locations.append((top, right, bottom, left))
            
            return face_locations
            
        except Exception as e:
            st.error(f"Error detecting faces: {str(e)}")
            return []
    
    def get_registered_names(self):
        """Get list of all registered names"""
        return self.known_face_names.copy()
    
    def delete_person(self, name):
        """Delete a person's face embedding and image"""
        try:
            # Delete embedding file
            embedding_path = os.path.join(self.faces_dir, f"{name}.pkl")
            if os.path.exists(embedding_path):
                os.remove(embedding_path)
            
            # Delete image file
            image_path = os.path.join(self.images_dir, f"{name}.jpg")
            if os.path.exists(image_path):
                os.remove(image_path)
            
            # Reload known faces
            self.load_known_faces()
            
            return True, f"Successfully deleted {name}"
            
        except Exception as e:
            return False, f"Error deleting {name}: {str(e)}"
    
    def verify_faces(self, img1, img2):
        """Verify if two images contain the same person"""
        try:
            result = DeepFace.verify(
                img1_path=img1,
                img2_path=img2,
                model_name=self.model_name,
                detector_backend=self.detector_backend,
                enforce_detection=False
            )
            
            return result['verified'], result['distance']
            
        except Exception as e:
            st.error(f"Error in face verification: {str(e)}")
            return False, 1.0
    
    def analyze_face(self, image):
        """Analyze face for additional attributes like age, gender, emotion"""
        try:
            # Convert PIL image to numpy array if needed
            if isinstance(image, Image.Image):
                image = np.array(image)
            
            # Analyze face attributes
            analysis = DeepFace.analyze(
                img_path=image,
                actions=['age', 'gender', 'emotion'],
                detector_backend=self.detector_backend,
                enforce_detection=False
            )
            
            if isinstance(analysis, list):
                analysis = analysis[0]
            
            return {
                'age': analysis.get('age', 'Unknown'),
                'gender': analysis.get('dominant_gender', 'Unknown'),
                'emotion': analysis.get('dominant_emotion', 'Unknown')
            }
            
        except Exception as e:
            st.error(f"Error analyzing face: {str(e)}")
            return {'age': 'Unknown', 'gender': 'Unknown', 'emotion': 'Unknown'}

def capture_image_from_camera():
    """Capture image from camera using OpenCV"""
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        return None, "Could not open camera"
    
    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Warm up camera
    for _ in range(10):
        ret, frame = cap.read()
        if not ret:
            cap.release()
            return None, "Could not capture image from camera"
    
    cap.release()
    
    # Convert BGR to RGB for display
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    return frame_rgb, "Image captured successfully"

def draw_face_boxes(image, face_locations, names):
    """Draw bounding boxes around detected faces with improved styling"""
    # Convert PIL image to numpy array if needed
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # Make a copy of the image
    output_image = image.copy()
    
    for (top, right, bottom, left), (name, confidence) in zip(face_locations, names):
        # Choose color based on recognition status
        if name == "Unknown":
            color = (255, 0, 0)  # Red for unknown
            label = "Unknown"
        else:
            color = (0, 255, 0)  # Green for recognized
            label = f"{name} ({confidence:.2f})"
        
        # Draw rectangle around face
        thickness = 2
        cv2.rectangle(output_image, (left, top), (right, bottom), color, thickness)
        
        # Calculate label size and position
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        label_thickness = 1
        
        (label_width, label_height), _ = cv2.getTextSize(label, font, font_scale, label_thickness)
        
        # Draw label background
        label_top = top - label_height - 10
        if label_top < 0:
            label_top = bottom + 10
            label_bottom = label_top + label_height + 10
        else:
            label_bottom = top
        
        cv2.rectangle(
            output_image, 
            (left, label_top), 
            (left + label_width + 10, label_bottom), 
            color, 
            cv2.FILLED
        )
        
        # Draw label text
        text_y = label_top + label_height + 5 if label_top < top else label_top + label_height
        cv2.putText(
            output_image, 
            label, 
            (left + 5, text_y), 
            font, 
            font_scale, 
            (255, 255, 255), 
            label_thickness
        )
    
    return output_image

def preprocess_image(image, target_size=(224, 224)):
    """Preprocess image for better face recognition"""
    try:
        # Convert PIL to numpy if needed
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        # Resize image if it's too large
        height, width = image.shape[:2]
        if width > 1024 or height > 1024:
            # Calculate new dimensions maintaining aspect ratio
            if width > height:
                new_width = 1024
                new_height = int(height * (1024 / width))
            else:
                new_height = 1024
                new_width = int(width * (1024 / height))
            
            image = cv2.resize(image, (new_width, new_height))
        
        # Enhance image quality
        # Apply histogram equalization for better contrast
        if len(image.shape) == 3:
            # Convert to YUV color space
            yuv = cv2.cvtColor(image, cv2.COLOR_RGB2YUV)
            # Apply histogram equalization to Y channel
            yuv[:,:,0] = cv2.equalizeHist(yuv[:,:,0])
            # Convert back to RGB
            image = cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB)
        else:
            # Grayscale image
            image = cv2.equalizeHist(image)
        
        return image
        
    except Exception as e:
        st.error(f"Error preprocessing image: {str(e)}")
        return image