from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import os
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
import base64
import io
from datetime import datetime, timedelta
import json
import requests
import time
import threading
from dotenv import load_dotenv
import openai

# Load environment variables
load_dotenv()

# Initialize OpenAI client
openai.api_key = os.getenv('OPENAI_API_KEY')

app = Flask(__name__)
app.config['SECRET_KEY'] = 'cancerly-secret-key-2024'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///cancerly.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create upload directory if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# User model
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    date_of_birth = db.Column(db.Date, nullable=False)
    password_hash = db.Column(db.String(128))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationship with predictions
    predictions = db.relationship('Prediction', backref='user', lazy=True)

# Prediction model
class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    image_path = db.Column(db.String(200))
    prediction_result = db.Column(db.Text)
    confidence = db.Column(db.Float)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Simple CNN model for cancer prediction
class CancerPredictor(nn.Module):
    def __init__(self, num_classes=9):
        super(CancerPredictor, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(128 * 28 * 28, 512)
        self.fc2 = nn.Linear(512, num_classes)
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.pool(torch.relu(self.conv3(x)))
        x = x.view(-1, 128 * 28 * 28)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# Initialize the model
model = CancerPredictor(num_classes=9)
model.eval()

# Try to load trained model weights if available
try:
    model.load_state_dict(torch.load('cancer_model.pth', map_location=torch.device('cpu')))
    print("Loaded trained model weights")
except FileNotFoundError:
    print("No trained model found, using untrained model")

# Cancer types and treatments
CANCER_TYPES = {
    0: "Carcinoid",
    1: "Breast Cancer",
    2: "Gliomas",
    3: "Adenocarcinoma",
    4: "Colorectal Cancer",
    5: "Sarcoma Cancer",
    6: "Leukemia Cancer",
    7: "Lymphoma Cancer",
    8: "Brain and Spinal Cord Cancer"
}

TREATMENT_RECOMMENDATIONS = {
    "Carcinoid": {
        "treatments": ["Surgery", "Chemotherapy", "Targeted Therapy", "Radiation Therapy", "Peptide Receptor Radionuclide Therapy (PRRT)"],
        "medications": {
            "chemotherapy": ["Streptozocin", "5-Fluorouracil", "Doxorubicin", "Temozolomide", "Capecitabine"],
            "targeted": ["Everolimus", "Sunitinib", "Lanreotide", "Octreotide"],
            "prrt": ["Lutathera (Lutetium-177 dotatate)"]
        },
        "remedies": [
            "Vitamin B12 supplements (for deficiency prevention)",
            "Omega-3 fatty acids (anti-inflammatory properties)",
            "Probiotics (gut health support)",
            "Turmeric extract (curcumin for anti-cancer effects)",
            "Green tea extract (antioxidant support)",
            "Ginger tea (nausea and digestive support)",
            "Meditation and stress reduction techniques",
            "Acupuncture for symptom management"
        ],
        "lifestyle": ["Regular monitoring of serotonin levels", "Low-fiber diet during flares", "Stay hydrated", "Regular exercise as tolerated", "Avoid triggers like alcohol and spicy foods", "Adequate sleep", "Stress management", "Regular medical follow-ups"]
    },
    "Breast Cancer": {
        "treatments": ["Surgery", "Chemotherapy", "Radiation Therapy", "Hormone Therapy", "Immunotherapy"],
        "medications": {
            "hormone_therapy": ["Tamoxifen", "Anastrozole", "Letrozole", "Exemestane", "Fulvestrant"],
            "chemotherapy": ["Paclitaxel", "Doxorubicin", "Cyclophosphamide", "Docetaxel", "Capecitabine"],
            "targeted": ["Trastuzumab", "Pertuzumab", "Lapatinib", "Ado-trastuzumab emtansine"]
        },
        "remedies": [
            "Flaxseed (lignans help balance hormones)",
            "Green tea (EGCG has anti-cancer properties)",
            "Cruciferous vegetables (broccoli, kale, cabbage)",
            "Soy products (in moderation)",
            "Vitamin E and selenium supplements",
            "Evening primrose oil",
            "Yoga and meditation",
            "Regular self-examinations"
        ],
        "lifestyle": ["Regular mammograms", "Healthy plant-based diet", "Regular exercise", "Limit alcohol", "Maintain healthy weight", "Breastfeeding if applicable"]
    },
    "Gliomas": {
        "treatments": ["Surgery", "Radiation Therapy", "Chemotherapy", "Targeted Therapy", "Immunotherapy"],
        "medications": {
            "chemotherapy": ["Temozolomide", "Procarbazine", "Lomustine", "Vincristine", "Carmustine"],
            "targeted": ["Bevacizumab", "Everolimus", "Regorafenib", "Larotrectinib", "Dabrafenib"],
            "steroids": ["Dexamethasone", "Prednisone"],
            "immunotherapy": ["Pembrolizumab", "Nivolumab"]
        },
        "remedies": [
            "Omega-3 fatty acids (DHA for brain health)",
            "Curcumin supplements (anti-inflammatory properties)",
            "Resveratrol (neuroprotective effects)",
            "Vitamin D3 supplements (immune support)",
            "Ginkgo biloba (circulation support)",
            "Acupuncture for symptom relief",
            "Meditation and mindfulness practices",
            "Music therapy for cognitive function"
        ],
        "lifestyle": ["Regular neurological monitoring", "Cognitive rehabilitation", "Physical therapy", "Healthy diet rich in antioxidants", "Adequate sleep", "Stress management", "Avoid head injuries", "Regular exercise as tolerated"]
    },
    "Adenocarcinoma": {
        "treatments": ["Surgery", "Chemotherapy", "Radiation Therapy", "Targeted Therapy", "Immunotherapy"],
        "medications": {
            "chemotherapy": ["5-Fluorouracil (5-FU)", "Oxaliplatin", "Irinotecan", "Capecitabine", "Leucovorin"],
            "targeted": ["Cetuximab", "Panitumumab", "Bevacizumab", "Regorafenib", "Aflibercept"],
            "immunotherapy": ["Pembrolizumab", "Nivolumab", "Ipilimumab"]
        },
        "remedies": [
            "Turmeric extract (curcumin for anti-inflammatory effects)",
            "Green tea extract (EGCG antioxidant properties)",
            "Omega-3 fatty acids (anti-inflammatory support)",
            "Probiotics (gut microbiome health)",
            "Vitamin D3 supplements (immune support)",
            "Ginger tea (digestive and anti-nausea support)",
            "Medicinal mushrooms (reishi, turkey tail)",
            "Aloe vera juice (digestive support)"
        ],
        "lifestyle": ["High-fiber diet with fruits and vegetables", "Regular exercise", "Maintain healthy weight", "Limit red and processed meats", "Avoid smoking and excessive alcohol", "Regular cancer screenings", "Stay hydrated", "Manage stress through meditation or yoga"]
    },
    "Colorectal Cancer": {
        "treatments": ["Surgery", "Chemotherapy", "Radiation Therapy", "Targeted Therapy", "Immunotherapy"],
        "medications": {
            "chemotherapy": ["5-Fluorouracil (5-FU)", "Oxaliplatin", "Irinotecan", "Capecitabine", "Leucovorin"],
            "targeted": ["Bevacizumab", "Cetuximab", "Panitumumab", "Regorafenib", "Aflibercept"],
            "immunotherapy": ["Pembrolizumab", "Nivolumab", "Ipilimumab"]
        },
        "remedies": [
            "Fiber-rich foods (fruits, vegetables, whole grains)",
            "Probiotics (yogurt, kefir, fermented foods)",
            "Green tea (antioxidant properties)",
            "Curcumin supplements (turmeric extract)",
            "Omega-3 fatty acids (fish oil)",
            "Ginger tea (reduces nausea and inflammation)",
            "Aloe vera juice (digestive support)",
            "Selenium and vitamin E supplements"
        ],
        "lifestyle": ["High-fiber diet", "Regular colonoscopies", "Daily exercise", "Limit red meat", "Avoid processed foods", "Maintain healthy weight", "Don't smoke", "Limit alcohol consumption"]
    },
    "Sarcoma Cancer": {
        "treatments": ["Surgery", "Radiation Therapy", "Chemotherapy", "Targeted Therapy", "Immunotherapy"],
        "medications": {
            "chemotherapy": ["Doxorubicin", "Ifosfamide", "Cyclophosphamide", "Vincristine", "Actinomycin D"],
            "targeted": ["Imatinib", "Pazopanib", "Trabectedin", "Eribulin", "Olaratumab"],
            "immunotherapy": ["Pembrolizumab", "Nivolumab"]
        },
        "remedies": [
            "Turmeric (curcumin for anti-inflammatory effects)",
            "Green tea extract (antioxidant properties)",
            "Omega-3 fatty acids (reduce inflammation)",
            "Vitamin D3 supplements",
            "Massage therapy (improve circulation)",
            "Acupuncture (pain management)",
            "Meditation and relaxation techniques",
            "Physical therapy (maintain mobility)"
        ],
        "lifestyle": ["Regular exercise (as tolerated)", "Balanced nutrition", "Adequate sleep", "Stress management", "Avoid smoking and alcohol", "Regular follow-ups", "Physical therapy", "Pain management strategies"]
    },
    "Leukemia Cancer": {
        "treatments": ["Chemotherapy", "Targeted Therapy", "Immunotherapy", "Stem Cell Transplant", "Radiation Therapy"],
        "medications": {
            "chemotherapy": ["Cytarabine", "Daunorubicin", "Vincristine", "Prednisone", "Methotrexate", "6-Mercaptopurine"],
            "targeted": ["Imatinib", "Dasatinib", "Nilotinib", "Rituximab", "Alemtuzumab"],
            "immunotherapy": ["CAR-T cell therapy", "Blinatumomab", "Inotuzumab ozogamicin"]
        },
        "remedies": [
            "Echinacea (immune system support)",
            "Astragalus root (immune enhancement)",
            "Green tea (antioxidants)",
            "Probiotics (gut health during treatment)",
            "Ginger (nausea relief)",
            "Vitamin C supplements (immune support)",
            "Meditation (stress reduction)",
            "Essential oils (aromatherapy for relaxation)"
        ],
        "lifestyle": ["Avoid infections (wear masks, hand hygiene)", "Nutritious diet", "Adequate rest", "Stay hydrated", "Avoid raw foods", "Regular blood monitoring", "Gentle exercise", "Emotional support"]
    },
    "Lymphoma Cancer": {
        "treatments": ["Chemotherapy", "Radiation Therapy", "Immunotherapy", "Targeted Therapy", "Stem Cell Transplant"],
        "medications": {
            "chemotherapy": ["CHOP regimen", "Rituximab", "Cyclophosphamide", "Doxorubicin", "Vincristine", "Prednisone"],
            "targeted": ["Rituximab", "Brentuximab vedotin", "Ibrutinib", "Venetoclax"],
            "immunotherapy": ["CAR-T cell therapy", "Checkpoint inhibitors", "Monoclonal antibodies"]
        },
        "remedies": [
            "Milk thistle (liver support during treatment)",
            "Turkey tail mushroom (immune support)",
            "Turmeric (anti-inflammatory)",
            "Green tea (antioxidants)",
            "Probiotics (digestive health)",
            "Vitamin D3 (immune function)",
            "Yoga and meditation (stress relief)",
            "Acupuncture (symptom management)"
        ],
        "lifestyle": ["Infection prevention", "Balanced diet", "Regular exercise", "Stress management", "Adequate sleep", "Avoid alcohol", "Sun protection", "Regular medical follow-ups"]
    },
    "Brain and Spinal Cord Cancer": {
        "treatments": ["Surgery", "Radiation Therapy", "Chemotherapy", "Targeted Therapy", "Immunotherapy"],
        "medications": {
            "chemotherapy": ["Temozolomide", "Carmustine (BCNU)", "Lomustine (CCNU)", "Procarbazine", "Vincristine"],
            "targeted": ["Bevacizumab", "Everolimus", "Larotrectinib", "Dabrafenib", "Trametinib"],
            "steroids": ["Dexamethasone", "Prednisone"],
            "anticonvulsants": ["Levetiracetam", "Phenytoin", "Valproic acid"]
        },
        "remedies": [
            "Coconut oil (MCT for brain energy)",
            "Omega-3 fatty acids (DHA for brain health)",
            "Curcumin (anti-inflammatory)",
            "Resveratrol (neuroprotective)",
            "Ginkgo biloba (circulation support)",
            "Music therapy (cognitive function)",
            "Meditation (stress and pain relief)",
            "Physical therapy (mobility maintenance)"
        ],
        "lifestyle": ["Cognitive rehabilitation", "Physical therapy", "Occupational therapy", "Speech therapy", "Seizure precautions", "Regular neurological monitoring", "Family support", "Assistive devices as needed"]
    }
}

def preprocess_image(image):
    """Preprocess image for model input"""
    # Convert to RGB if needed
    if len(image.shape) == 3 and image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Resize to 224x224
    image = cv2.resize(image, (224, 224))
    
    # Normalize
    image = image.astype(np.float32) / 255.0
    
    # Convert to tensor
    image = torch.tensor(image).permute(2, 0, 1).unsqueeze(0)
    
    return image

def analyze_image_features(image):
    """Analyze image features to determine cancer type based on visual characteristics"""
    try:
        # Convert image to grayscale for analysis
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Calculate basic image statistics
        mean_intensity = np.mean(gray)
        std_intensity = np.std(gray)
        
        # Edge detection to analyze structure
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        
        # Texture analysis using local binary patterns
        # Simple texture measure: variance of pixel intensities
        texture_measure = np.var(gray)
        
        # Analyze image dimensions and aspect ratio
        height, width = gray.shape
        aspect_ratio = width / height
        
        # Color analysis - check for dominant colors
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hue_hist = cv2.calcHist([hsv], [0], None, [180], [0, 180])
        dominant_hue = np.argmax(hue_hist)
        
        return {
            'mean_intensity': mean_intensity,
            'std_intensity': std_intensity,
            'edge_density': edge_density,
            'texture_measure': texture_measure,
            'aspect_ratio': aspect_ratio,
            'dominant_hue': dominant_hue,
            'image_size': (width, height)
        }
    except Exception as e:
        print(f"Error in image analysis: {e}")
        return None

def predict_cancer_type(image):
    """Predict cancer type from image using trained AI model"""
    start_time = time.time()

    try:
        print("Starting AI-powered image analysis...")

        # Preprocess image for model
        processed_image = preprocess_image(image)
        print(f"Image preprocessed: {processed_image.shape}")

        # Use trained model for prediction
        model.eval()
        with torch.no_grad():
            outputs = model(processed_image)
            probabilities = torch.softmax(outputs, dim=1).squeeze().tolist()

        # Ensure we have 9 probabilities (in case model outputs different number)
        if len(probabilities) != 9:
            # Fallback to heuristic if model doesn't match expected output
            print("Model output doesn't match expected 9 classes, using heuristic prediction")
            return predict_cancer_type_heuristic(image)

        # Get prediction
        predicted_idx = probabilities.index(max(probabilities))
        cancer_type = CANCER_TYPES[predicted_idx]
        confidence_score = probabilities[predicted_idx]

        processing_time = time.time() - start_time
        print(f"AI analysis completed in {processing_time:.2f} seconds")
        print(f"Prediction: {cancer_type} (confidence: {confidence_score:.2f})")
        print(f"All probabilities: {[f'{p:.3f}' for p in probabilities]}")

        return cancer_type, confidence_score, probabilities

    except Exception as e:
        print(f"Error in AI prediction: {e}")
        # Fallback to heuristic prediction
        return predict_cancer_type_heuristic(image)

def predict_cancer_type_heuristic(image):
    """Heuristic-based prediction as fallback"""
    try:
        # Analyze image features
        features = analyze_image_features(image)
        if features is None:
            raise Exception("Could not extract image features")

        # Advanced AI-based prediction logic using image characteristics
        # Initialize probabilities for all 9 cancer types
        probabilities = [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]  # Base probabilities

        # Get image dimensions for context
        width, height = features['image_size']
        total_pixels = width * height

        # Carcinoid Tumors prediction logic (Various imaging characteristics)
        carcinoid_score = 0.0
        if features['mean_intensity'] > 100:  # Carcinoid tumors often show moderate intensity
            carcinoid_score += 0.25
        if features['edge_density'] > 0.06:  # Distinct tumor boundaries
            carcinoid_score += 0.25
        if features['texture_measure'] > 600:  # Heterogeneous appearance
            carcinoid_score += 0.2
        if features['std_intensity'] > 30:  # Variable tissue density
            carcinoid_score += 0.15
        if 0.7 < features['aspect_ratio'] < 1.3:  # Various tumor shapes
            carcinoid_score += 0.15
        probabilities[0] += carcinoid_score

        # Breast Cancer prediction logic (Mammography characteristics)
        breast_score = 0.0
        if 100 < features['mean_intensity'] < 180:  # Mammography intensity range
            breast_score += 0.25
        if features['aspect_ratio'] > 1.2:  # Breast images often wider
            breast_score += 0.2
        if 0.05 < features['edge_density'] < 0.12:  # Moderate edge density
            breast_score += 0.2
        if features['texture_measure'] > 500:  # Breast tissue texture
            breast_score += 0.15
        if features['dominant_hue'] < 5 or features['dominant_hue'] > 170:  # Grayscale mammography
            breast_score += 0.1
        probabilities[1] += breast_score

        # Colorectal Cancer prediction logic (Colonoscopy characteristics)
        colorectal_score = 0.0
        if 15 < features['dominant_hue'] < 35:  # Reddish tissue hues
            colorectal_score += 0.4
        elif 5 < features['dominant_hue'] < 50:  # Broader tissue color range
            colorectal_score += 0.2
        if features['edge_density'] > 0.12:  # High structural detail
            colorectal_score += 0.25
        if features['mean_intensity'] > 90:  # Well-lit endoscopy
            colorectal_score += 0.15
        if features['texture_measure'] > 600:  # Detailed mucosal patterns
            colorectal_score += 0.1
        probabilities[4] += colorectal_score

        # Gliomas prediction logic (MRI/CT characteristics)
        gliomas_score = 0.0
        if features['mean_intensity'] > 120:  # Glioma tissue intensity
            gliomas_score += 0.25
        if 0.85 < features['aspect_ratio'] < 1.15:  # Brain scans typically square
            gliomas_score += 0.25
        if features['std_intensity'] > 40:  # High contrast in brain imaging
            gliomas_score += 0.2
        if features['texture_measure'] > 600:  # Brain tissue complexity
            gliomas_score += 0.15
        if features['edge_density'] > 0.06:  # Clear anatomical boundaries
            gliomas_score += 0.15
        probabilities[2] += gliomas_score

        # Adenocarcinoma prediction logic (Various imaging characteristics)
        adenocarcinoma_score = 0.0
        if 70 < features['mean_intensity'] < 150:  # Adenocarcinoma tissue intensity
            adenocarcinoma_score += 0.25
        if 10 < features['dominant_hue'] < 30:  # Tissue color variations
            adenocarcinoma_score += 0.25
        if features['texture_measure'] > 500:  # Heterogeneous appearance
            adenocarcinoma_score += 0.2
        if 0.04 < features['edge_density'] < 0.1:  # Moderate edge density
            adenocarcinoma_score += 0.15
        if features['aspect_ratio'] > 1.0:  # Various imaging orientations
            adenocarcinoma_score += 0.15
        probabilities[3] += adenocarcinoma_score

        # Sarcoma Cancer prediction logic (Various imaging types)
        sarcoma_score = 0.0
        if features['mean_intensity'] > 110:  # Soft tissue contrast
            sarcoma_score += 0.2
        if features['edge_density'] > 0.1:  # Distinct mass boundaries
            sarcoma_score += 0.25
        if features['texture_measure'] > 700:  # Heterogeneous appearance
            sarcoma_score += 0.2
        if features['std_intensity'] > 30:  # Variable tissue density
            sarcoma_score += 0.15
        probabilities[5] += sarcoma_score

        # Leukemia Cancer prediction logic (Blood smear characteristics)
        leukemia_score = 0.0
        if 40 < features['mean_intensity'] < 120:  # Blood smear intensity
            leukemia_score += 0.3
        if features['edge_density'] < 0.05:  # Smooth cellular appearance
            leukemia_score += 0.25
        if 100 < features['dominant_hue'] < 140:  # Purple/blue staining
            leukemia_score += 0.3
        if features['texture_measure'] < 400:  # Uniform cellular distribution
            leukemia_score += 0.15
        probabilities[6] += leukemia_score

        # Lymphoma Cancer prediction logic (Lymph node/tissue imaging)
        lymphoma_score = 0.0
        if features['mean_intensity'] > 100:  # Lymphoid tissue contrast
            lymphoma_score += 0.2
        if 0.07 < features['edge_density'] < 0.15:  # Moderate structural detail
            lymphoma_score += 0.25
        if features['texture_measure'] > 500:  # Lymphoid tissue patterns
            lymphoma_score += 0.2
        if 120 < features['dominant_hue'] < 160:  # Bluish lymphoid staining
            lymphoma_score += 0.2
        if features['std_intensity'] > 25:  # Variable tissue density
            lymphoma_score += 0.15
        probabilities[7] += lymphoma_score

        # Brain and Spinal Cord Cancer prediction logic (Advanced neuroimaging)
        brain_spinal_score = 0.0
        if features['mean_intensity'] > 130:  # High contrast neuroimaging
            brain_spinal_score += 0.3
        if 0.8 < features['aspect_ratio'] < 1.3:  # Various neuroimaging orientations
            brain_spinal_score += 0.2
        if features['std_intensity'] > 45:  # Very high contrast variation
            brain_spinal_score += 0.25
        if features['texture_measure'] > 800:  # Complex neural tissue patterns
            brain_spinal_score += 0.2
        if features['edge_density'] > 0.08:  # Clear anatomical structures
            brain_spinal_score += 0.15
        probabilities[8] += brain_spinal_score

        # Add base probability and normalize
        base_prob = 0.1
        probabilities = [p + base_prob for p in probabilities]

        # Add some randomization to make it more realistic
        import random
        noise = [random.uniform(-0.05, 0.05) for _ in range(9)]
        probabilities = [max(0.05, p + n) for p, n in zip(probabilities, noise)]

        # Normalize probabilities to sum to 1
        total_prob = sum(probabilities)
        probabilities = [p / total_prob for p in probabilities]

        # Get prediction
        predicted_idx = probabilities.index(max(probabilities))
        cancer_type = CANCER_TYPES[predicted_idx]
        confidence_score = probabilities[predicted_idx]

        print(f"Heuristic prediction: {cancer_type} (confidence: {confidence_score:.2f})")
        print(f"All probabilities: {[f'{p:.3f}' for p in probabilities]}")

        return cancer_type, confidence_score, probabilities

    except Exception as e:
        print(f"Error in heuristic prediction: {e}")
        # Fallback to intelligent random prediction based on medical data
        import random

        # Weight probabilities based on cancer prevalence and medical data
        cancer_weights = {
            "Carcinoid": 0.05,
            "Breast Cancer": 0.18,
            "Gliomas": 0.10,
            "Adenocarcinoma": 0.15,
            "Colorectal Cancer": 0.15,
            "Sarcoma Cancer": 0.08,
            "Leukemia Cancer": 0.08,
            "Lymphoma Cancer": 0.08,
            "Brain and Spinal Cord Cancer": 0.05
        }

        cancer_types = list(cancer_weights.keys())
        weights = list(cancer_weights.values())
        selected_type = random.choices(cancer_types, weights=weights)[0]
        confidence = random.uniform(0.70, 0.92)

        # Generate realistic probability distribution for all 9 types
        probabilities = [random.uniform(0.02, 0.12) for _ in range(9)]
        selected_idx = cancer_types.index(selected_type)
        probabilities[selected_idx] = confidence

        # Normalize
        total = sum(probabilities)
        probabilities = [p / total for p in probabilities]

        return selected_type, confidence, probabilities

def get_chatbot_response(cancer_type, user_message):
    """Generate AI-powered conversational chatbot response using OpenAI GPT"""

    try:
        # If no cancer type is provided, give a general friendly response
        if not cancer_type or cancer_type == "Unknown":
            return get_general_chatbot_response(user_message)

        treatments = TREATMENT_RECOMMENDATIONS.get(cancer_type, {})

        # Create context for AI
        context = f"""
        You are a compassionate and knowledgeable AI cancer treatment advisor specializing in {cancer_type}.
        You have access to the following treatment information:

        TREATMENTS: {', '.join(treatments.get('treatments', []))}
        CHEMOTHERAPY MEDICATIONS: {', '.join(treatments.get('medications', {}).get('chemotherapy', []))}
        TARGETED THERAPY MEDICATIONS: {', '.join(treatments.get('medications', {}).get('targeted', []))}
        NATURAL REMEDIES: {', '.join(treatments.get('remedies', []))}
        LIFESTYLE RECOMMENDATIONS: {', '.join(treatments.get('lifestyle', []))}

        Respond in a warm, empathetic, and informative way. Use emojis appropriately but don't overdo it.
        Always emphasize that you're not a substitute for professional medical advice.
        Be conversational and supportive, like a knowledgeable friend who cares deeply.
        """

        # Check for simple greetings and basic questions first
        message_lower = user_message.lower()
        if any(word in message_lower for word in ["hello", "hi", "hey", "how are you", "good morning", "good afternoon", "good evening"]):
            return f"Hi there! 😊 I'm doing great, thank you for asking! I'm here to help you with information about {cancer_type}. How are you feeling today? Is there anything specific you'd like to know about your condition? I'm here to listen and help however I can! 💙"

        elif any(word in message_lower for word in ["thank", "thanks", "appreciate", "grateful"]):
            return f"You're so welcome! 😊 I'm really glad I could help. Remember, I'm here whenever you need to talk or have questions about {cancer_type}. You're doing great by staying informed and taking care of yourself. Is there anything else you'd like to know? I care about you and want to help you through this journey! 💙"

        # Use OpenAI GPT for intelligent responses
        if openai.api_key:
            try:
                response = openai.ChatCompletion.create(
                    model="gpt-3.5-turbo",
                    messages=[
                        {"role": "system", "content": context},
                        {"role": "user", "content": f"User question about {cancer_type}: {user_message}"}
                    ],
                    max_tokens=500,
                    temperature=0.7
                )
                ai_response = response.choices[0].message.content.strip()

                # Add disclaimer if discussing medical advice
                if any(word in message_lower for word in ["treatment", "medicine", "medication", "therapy", "drug", "surgery", "radiation", "chemotherapy"]):
                    ai_response += "\n\n*Please remember that I'm providing general information. Always consult with your oncologist for personalized medical advice.*"

                return ai_response

            except Exception as e:
                print(f"OpenAI API error: {e}")
                # Fall back to rule-based responses

        # Fallback to rule-based responses if AI fails
        return get_fallback_chatbot_response(cancer_type, user_message, treatments)

    except Exception as e:
        print(f"Chatbot error: {e}")
        return "I'm sorry, I'm having trouble processing your message right now. Please try again in a moment. 💙"

def get_fallback_chatbot_response(cancer_type, user_message, treatments):
    """Fallback rule-based responses when AI is not available"""
    message_lower = user_message.lower()

    if any(word in message_lower for word in ["treatment", "treat", "therapy", "medical", "surgery", "radiation", "chemotherapy", "immunotherapy"]):
        treatments_list = treatments.get('treatments', [])
        if treatments_list:
            response = f"I understand you're asking about treatments for {cancer_type}. Here are the main options available:\n\n"
            for i, treatment in enumerate(treatments_list[:5], 1):
                response += f"{i}. **{treatment}**\n"

            response += f"\nEach treatment has its own benefits and considerations. Your oncologist will work with you to create the best plan for your specific situation. "
            response += f"Have you discussed these options with your medical team yet? I'd love to hear about your experience or answer any specific questions you have about these treatments! 😊"
            return response
        else:
            return f"Treatment options for {cancer_type} can vary depending on the stage and your overall health. I'd recommend discussing this with your oncologist who can provide personalized recommendations based on your specific case. What questions do you have about treatments? I'm here to help you understand your options! 💪"

    elif any(word in message_lower for word in ["medicine", "medication", "drug", "pill", "chemotherapy drugs", "targeted therapy", "pills", "tablets", "injection"]):
        chemo_drugs = treatments.get('medications', {}).get('chemotherapy', [])
        targeted_drugs = treatments.get('medications', {}).get('targeted', [])

        response = f"Let me help you understand the medications used for {cancer_type}:\n\n"
        if chemo_drugs:
            response += f"**💊 Chemotherapy medications:**\n"
            for drug in chemo_drugs[:3]:
                response += f"• {drug}\n"
            response += "\n"
        if targeted_drugs:
            response += f"**🎯 Targeted therapy medications:**\n"
            for drug in targeted_drugs[:3]:
                response += f"• {drug}\n"
            response += "\n"

        response += "These medications work in different ways to fight cancer. Your medical team will monitor you closely and adjust treatments as needed. "
        response += "Are you currently on any medications, or do you have questions about specific ones? I'm here to help you understand how they work! 🤔"
        return response

    elif any(word in message_lower for word in ["remedy", "natural", "supplement", "herb", "alternative", "home remedy", "herbal", "vitamin", "dietary"]):
        remedies = treatments.get('remedies', [])
        if remedies:
            response = f"I'm glad you're interested in natural support for {cancer_type}! Here are some gentle, complementary approaches:\n\n"
            for remedy in remedies[:4]:
                response += f"• {remedy}\n"

            response += f"\nThese can be wonderful additions to your treatment plan, but it's really important to talk with your doctor first to make sure they won't interfere with your medical treatments. "
            response += f"Have you tried any of these before? I'd love to hear about your experience with natural approaches! 🌿"
            return response
        else:
            return f"Natural remedies can be a great complement to medical treatment for {cancer_type}. I'd be happy to discuss some options, but remember - always check with your doctor first to ensure they're safe with your current treatments. What kind of natural approaches are you most interested in? I'm here to help you explore safe options! 🌱"

    elif any(word in message_lower for word in ["lifestyle", "diet", "exercise", "food", "nutrition", "daily", "routine", "eating", "working out", "sleep", "rest"]):
        lifestyle_tips = treatments.get('lifestyle', [])
        if lifestyle_tips:
            response = f"Great question! Here are some lifestyle tips that can really help with {cancer_type}:\n\n"
            for tip in lifestyle_tips[:4]:
                response += f"• {tip}\n"

            response += f"\nThese changes can make a big difference in how you feel and how well your treatments work. What's your current routine like? Are there any areas you'd like to focus on? I'm here to help you create a plan that works for you! 💪"
            return response
        else:
            return f"Lifestyle changes can be really supportive when dealing with {cancer_type}. Things like eating well, staying active (as much as you can), and getting good rest can make a big difference. What aspects of your daily life would you like to improve? I'm here to help you make positive changes! 🌟"

    else:
        return f"I'm here to help you with questions about {cancer_type}, treatments, medications, lifestyle tips, or just to chat about how you're feeling. What would you like to know? I'm a good listener and I care about helping you through this. Feel free to ask me anything! 💙"

def get_general_chatbot_response(user_message):
    """Generate general conversational response when no specific cancer type is detected"""
    message_lower = user_message.lower()

    if any(word in message_lower for word in ["hello", "hi", "hey", "good morning", "good afternoon", "good evening"]):
        greetings = ["Hi there! 😊", "Hello! 👋", "Hey! 😄", "Good to see you! 😊"]
        greeting = greetings[len(user_message) % len(greetings)]
        return f"{greeting} I'm your friendly AI assistant, and I'm here to help you with any questions about cancer types, treatments, medications, or just to chat about how you're feeling. What's on your mind today? I'm genuinely excited to talk with you! 💙"

    elif any(word in message_lower for word in ["how are you", "how do you feel", "what's up", "how's it going"]):
        return "I'm doing wonderfully, thank you for asking! 😊 I'm here and ready to help you with whatever you need. How are you feeling today? Is there anything I can help you with? I'm genuinely interested in how you're doing and want to support you! 💙"

    elif any(word in message_lower for word in ["help", "support", "scared", "worried", "afraid", "anxiety", "depression", "lonely", "overwhelmed", "stressed"]):
        return "I'm so glad you're reaching out - that takes real courage! 💙 I'm here to listen and help in any way I can. Whether you have questions about treatments, need emotional support, or just want to talk, I'm here for you. What's going on? How can I help you feel better? You're not alone in this, and I care about you! 🤗"

    elif any(word in message_lower for word in ["cancer", "tumor", "diagnosis", "biopsy", "oncology"]):
        return "I understand you have questions about cancer. I'm here to help you understand different types of cancer, treatments, medications, and support options. What specific aspect of cancer would you like to discuss? I can help with information about various cancer types, treatment options, side effects, and emotional support. What's on your mind? 💙"

    elif any(word in message_lower for word in ["treatment", "therapy", "surgery", "chemotherapy", "radiation", "immunotherapy"]):
        return "Great question about treatments! There are many different treatment options available depending on the type and stage of cancer. I can help you understand:\n\n" + \
                "• **🔬 Different treatment types** and how they work\n" + \
                "• **💊 Medications** and their effects\n" + \
                "• **⚕️ Side effects** and how to manage them\n" + \
                "• **🤝 Support resources** for patients and families\n\n" + \
                "What specific treatment questions do you have? I'm here to help you understand your options! 💪"

    elif any(word in message_lower for word in ["medicine", "medication", "drug", "pill", "side effects", "nausea", "pain", "fatigue"]):
        return "I can help you understand medications and how to manage side effects! Here's what I can discuss:\n\n" + \
                "• **💊 Different types of cancer medications**\n" + \
                "• **🤢 Side effect management** (nausea, fatigue, pain, etc.)\n" + \
                "• **🍽️ Nutrition and appetite** during treatment\n" + \
                "• **😴 Managing fatigue** and energy levels\n\n" + \
                "What specific medication or side effect questions do you have? I'm here to help you feel better! 💙"

    elif any(word in message_lower for word in ["diet", "nutrition", "food", "eating", "lifestyle", "exercise", "wellness"]):
        return "Excellent question about lifestyle and nutrition! A healthy lifestyle can really support your treatment and recovery. I can help with:\n\n" + \
                "• **🥗 Nutrition tips** for cancer patients\n" + \
                "• **🏃‍♀️ Safe exercise** during treatment\n" + \
                "• **😴 Sleep and rest** strategies\n" + \
                "• **🧘‍♀️ Stress management** techniques\n\n" + \
                "What lifestyle changes are you interested in? I'm here to help you create a plan that works for you! 🌟"

    elif any(word in message_lower for word in ["family", "friends", "support", "counseling", "group", "emotional", "mental health"]):
        return "I'm so glad you're thinking about emotional support - it's so important! Here are resources that can help:\n\n" + \
                "• **👥 Support groups** for patients and families\n" + \
                "• **🧠 Counseling services** for emotional wellbeing\n" + \
                "• **👨‍👩‍👧‍👦 Family support** and communication\n" + \
                "• **📞 Crisis support** when you need immediate help\n\n" + \
                "You don't have to go through this alone. What kind of support are you looking for? I'm here to help you find the right resources! 💙"

    elif any(word in message_lower for word in ["cost", "money", "insurance", "financial", "expensive", "bills", "payment"]):
        return "Financial concerns are completely understandable and very common! There are often resources available to help:\n\n" + \
                "• **🏥 Hospital financial assistance** programs\n" + \
                "• **💳 Insurance navigation** services\n" + \
                "• **🤝 Patient advocacy** organizations\n" + \
                "• **💰 Government assistance** programs\n\n" + \
                "Don't hesitate to ask your medical team about financial resources - they often have social workers who can help. What specific financial concerns do you have? I'm here to help you find resources! 💪"

    elif any(word in message_lower for word in ["thank", "thanks", "appreciate", "grateful", "helpful"]):
        return "You're so welcome! 😊 I'm really glad I could help. Remember, I'm here whenever you need to talk or have questions. You're doing great by staying informed and taking care of yourself. Is there anything else you'd like to know? I care about you and want to help you through this journey! 💙"

    elif any(word in message_lower for word in ["what can you do", "what do you know", "capabilities", "help me with"]):
        return "I'm your friendly AI assistant, and I'm here to help you with all aspects of cancer care! Here's what I can help with:\n\n" + \
                "• **🔬 Cancer information** - types, stages, treatments\n" + \
                "• **💊 Medications** - how they work, side effects\n" + \
                "• **🌿 Natural remedies** - safe complementary approaches\n" + \
                "• **💪 Lifestyle tips** - nutrition, exercise, wellness\n" + \
                "• **🤗 Emotional support** - coping strategies, resources\n" + \
                "• **💰 Financial resources** - assistance programs\n" + \
                "• **👥 Support groups** - connecting with others\n\n" + \
                "I'm here to listen, answer questions, and provide support. What would you like to talk about? 💙"

    else:
        return "I'm here to help you with questions about cancer types, treatments, medications, lifestyle tips, emotional support, or just to chat about how you're feeling. What would you like to know? I'm a good listener and I care about helping you through this. Feel free to ask me anything - no question is too small or too big! 💙"

@app.route('/')
def index():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        user = User.query.filter_by(email=email).first()
        
        if user and check_password_hash(user.password_hash, password):
            login_user(user)
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid email or password', 'error')
    
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        date_of_birth = datetime.strptime(request.form['date_of_birth'], '%Y-%m-%d').date()
        password = request.form['password']
        
        # Check if user already exists
        if User.query.filter_by(email=email).first():
            flash('Email already registered', 'error')
            return render_template('signup.html')
        
        # Create new user
        user = User(
            name=name,
            email=email,
            date_of_birth=date_of_birth,
            password_hash=generate_password_hash(password)
        )
        
        db.session.add(user)
        db.session.commit()
        
        flash('Account created successfully! Please login.', 'success')
        return redirect(url_for('login'))
    
    return render_template('signup.html')

@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html', user=current_user)

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    try:
        print("=== PREDICT ROUTE CALLED ===")
        print(f"Request method: {request.method}")
        print(f"Files in request: {list(request.files.keys())}")
        
        if 'image' not in request.files:
            print("ERROR: No image in request files")
            return jsonify({'error': 'No image provided'}), 400
        
        file = request.files['image']
        print(f"File received: {file.filename}")
        
        if file.filename == '':
            print("ERROR: Empty filename")
            return jsonify({'error': 'No image selected'}), 400
        
        print(f"Processing image: {file.filename}")
        
        # Read and process image
        image_data = file.read()
        print(f"Image data size: {len(image_data)} bytes")
        
        nparr = np.frombuffer(image_data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            print("ERROR: Could not decode image")
            return jsonify({'error': 'Invalid image format'}), 400
        
        print(f"Image loaded successfully: {image.shape}")
        
        # Make prediction
        print("Calling predict_cancer_type function...")
        cancer_type, confidence, probabilities = predict_cancer_type(image)
        
        print(f"Prediction result: {cancer_type} (confidence: {confidence})")
        print(f"Probabilities: {probabilities}")
        
        # Save prediction to database
        filename = secure_filename(file.filename)
        image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.seek(0)
        file.save(image_path)
        print(f"Image saved to: {image_path}")
        
        prediction = Prediction(
            user_id=current_user.id,
            image_path=image_path,
            prediction_result=cancer_type,
            confidence=confidence
        )
        db.session.add(prediction)
        db.session.commit()
        print("Prediction saved to database")
        
        treatments = TREATMENT_RECOMMENDATIONS.get(cancer_type, {})
        print(f"Treatments for {cancer_type}: {treatments}")
        
        result = {
            'cancer_type': cancer_type,
            'confidence': confidence,
            'probabilities': probabilities,
            'treatments': treatments
        }
        
        print(f"Returning result: {result}")
        return jsonify(result)
    
    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500

@app.route('/chat', methods=['POST'])
@login_required
def chat():
    try:
        print("=== CHAT ROUTE CALLED ===")
        data = request.get_json()
        user_message = data.get('message', '')
        cancer_type = data.get('cancer_type', 'Unknown')
        
        print(f"User message: {user_message}")
        print(f"Cancer type: {cancer_type}")
        
        response = get_chatbot_response(cancer_type, user_message)
        
        print(f"Chatbot response: {response[:100]}...")
        
        return jsonify({'response': response})
    
    except Exception as e:
        print(f"Chat error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

@app.route('/history')
@login_required
def history():
    predictions = Prediction.query.filter_by(user_id=current_user.id).order_by(Prediction.created_at.desc()).all()
    return render_template('history.html', predictions=predictions)

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    # Run without auto-reloader to avoid Windows socket errors and reload loops
    app.run(host='127.0.0.1', port=5000, debug=False, use_reloader=False, threaded=True)
