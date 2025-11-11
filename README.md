# Cancerly - AI-Based Cancer Type Prediction System

A comprehensive web application that uses artificial intelligence to predict cancer types from medical images (X-rays, CT scans, or medical reports) and provides treatment recommendations through an AI chatbot.

## Features

- **User Authentication**: Secure login/signup system with user information management
- **Medical Image Upload**: Support for uploading medical images or capturing them via camera
- **AI Cancer Prediction**: Deep learning model to predict cancer types from medical images
- **Enhanced Treatment Recommendations**: Comprehensive medicine and remedy suggestions
- **Advanced AI Chatbot**: Detailed medical discussions and treatment guidance
- **Processing Time Management**: 10-15 minute processing time limits with progress indicators
- **Modern Animated UI**: Beautiful blue-green themed interface with animated elements
- **Prediction History**: Track and view past predictions
- **Camera Integration**: Real-time camera capture with visibility improvements

## Technology Stack

- **Backend**: Python Flask
- **AI/ML**: PyTorch, OpenCV, NumPy, Pandas
- **Database**: SQLite with SQLAlchemy
- **Frontend**: HTML5, CSS3, JavaScript, Bootstrap 5
- **Authentication**: Flask-Login with password hashing

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd ai-cancer-prediction
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the AI model** (optional - for demonstration):
   ```bash
   python train_model.py
   ```

4. **Run the application**:
   ```bash
   python app.py
   ```

5. **Access the application**:
   Open your browser and navigate to `http://localhost:5000`

## Usage

### 1. User Registration/Login
- Create an account with your name, email, date of birth, and password
- Login with your credentials to access the dashboard

### 2. Upload Medical Images
- **File Upload**: Click "Choose File" to select medical images from your device
- **Camera Capture**: Use the camera feature to capture images directly
- **Supported Formats**: JPEG, PNG, and other common image formats

### 3. AI Analysis
- Click "Analyze Image" to process the uploaded image
- The system will predict the cancer type with confidence scores
- Results include predicted cancer type and initial treatment recommendations

### 4. AI Treatment Advisor
- Chat with the AI assistant for personalized treatment advice
- Ask about:
  - Treatment options
  - Medications
  - Lifestyle recommendations
  - General questions about the predicted cancer type

### 5. View History
- Access your prediction history from the navigation menu
- View past predictions, confidence scores, and uploaded images

## Cancer Types Supported

The system can predict the following cancer types:
1. **Lung Cancer**
2. **Breast Cancer**
3. **Brain Cancer**
4. **Skin Cancer**
5. **Liver Cancer**

## Treatment Information

For each cancer type, the system provides:
- **Treatment Options**: Surgery, chemotherapy, radiation therapy, targeted therapy
- **Medications**: Specific drugs commonly used for treatment
- **Lifestyle Recommendations**: Diet, exercise, and preventive measures

## Important Disclaimers

⚠️ **Medical Disclaimer**: This application is for educational and demonstration purposes only. The AI predictions and treatment recommendations should NOT be used as a substitute for professional medical advice, diagnosis, or treatment. Always consult with qualified healthcare professionals for medical decisions.

⚠️ **Data Privacy**: All uploaded medical images and user data are stored locally. Ensure you follow proper data protection protocols in production environments.

## File Structure

```
ai-cancer-prediction/
├── app.py                 # Main Flask application
├── train_model.py         # Model training script
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── templates/            # HTML templates
│   ├── base.html
│   ├── login.html
│   ├── signup.html
│   ├── dashboard.html
│   └── history.html
├── static/               # Static files
│   └── uploads/          # Uploaded images
└── cancer_model.pth      # Trained model (generated after training)
```

## Configuration

### Environment Variables
Create a `.env` file for configuration:
```
SECRET_KEY=your-secret-key-here
DATABASE_URL=sqlite:///cancer_prediction.db
UPLOAD_FOLDER=static/uploads
```

### Model Customization
- Modify `CANCER_TYPES` dictionary in `app.py` to add/remove cancer types
- Update `TREATMENT_RECOMMENDATIONS` for different treatment options
- Adjust the CNN architecture in `CancerPredictor` class for different model structures

## Development

### Adding New Features
1. **New Cancer Types**: Update the `CANCER_TYPES` and `TREATMENT_RECOMMENDATIONS` dictionaries
2. **Enhanced Chatbot**: Modify the `get_chatbot_response` function for more sophisticated responses
3. **Model Improvements**: Train with real medical datasets for better accuracy

### API Endpoints
- `POST /predict`: Upload and analyze medical images
- `POST /chat`: Send messages to the AI chatbot
- `GET /history`: Retrieve prediction history

## Troubleshooting

### Common Issues
1. **Camera not working**: Ensure browser permissions are granted for camera access
2. **Upload failures**: Check file size limits (16MB max) and supported formats
3. **Model errors**: Ensure PyTorch is properly installed and model files exist

### Performance Optimization
- Use GPU acceleration for faster model inference
- Implement image preprocessing optimization
- Add caching for frequently accessed data

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Support

For support and questions, please open an issue in the repository or contact the development team.

---

**Remember**: This is a demonstration system. For production use with real medical data, ensure compliance with healthcare regulations and implement proper security measures.
