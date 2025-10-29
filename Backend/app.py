# ============================================================================
# FILE 1: app.py
# Main Flask application - API endpoints
# ============================================================================

"""
Mental Health Prediction API
Flask backend for BERT-based depression detection

Run this file to start the API server:
    python app.py

Endpoints:
    GET  /              - API info
    POST /predict       - Make prediction
    GET  /health        - Health check
    GET  /stats         - Model statistics
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from datetime import datetime
import logging
from predictor import MentalHealthPredictor
from config import Config
import traceback

# Initialize Flask app
app = Flask(__name__)

# Enable CORS for frontend communication
CORS(app, resources={
    r"/*": {
        "origins": "*",
        "methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Content-Type"]
    }
})

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize predictor
logger.info("Initializing Mental Health Predictor...")
try:
    predictor = MentalHealthPredictor(
        model_path=Config.MODEL_PATH,
        model_name=Config.MODEL_NAME
    )
    logger.info("✅ Predictor initialized successfully")
except Exception as e:
    logger.error(f"❌ Failed to initialize predictor: {str(e)}")
    predictor = None

# Statistics tracking
prediction_stats = {
    'total_predictions': 0,
    'depressed_predictions': 0,
    'non_depressed_predictions': 0,
    'high_risk_count': 0,
    'moderate_risk_count': 0,
    'low_risk_count': 0,
    'average_confidence': 0.0,
    'last_prediction_time': None
}


# ============================================================================
# ROUTES / ENDPOINTS
# ============================================================================

@app.route('/', methods=['GET'])
def home():
    """
    Root endpoint - API information
    
    Returns:
        JSON with API info
    """
    return jsonify({
        'name': 'Mental Health Prediction API',
        'version': '1.0.0',
        'status': 'online',
        'model': Config.MODEL_NAME,
        'device': str(predictor.device) if predictor else 'N/A',
        'endpoints': {
            'predict': '/predict (POST)',
            'health': '/health (GET)',
            'stats': '/stats (GET)'
        },
        'documentation': 'Send POST request to /predict with JSON: {"text": "your text here"}',
        'timestamp': datetime.now().isoformat()
    })


@app.route('/predict', methods=['POST', 'OPTIONS'])
def predict():
    """
    Main prediction endpoint
    
    Request JSON:
        {
            "text": "I feel so hopeless and alone..."
        }
    
    Response JSON:
        {
            "prediction": "Depressed",
            "confidence": 0.92,
            "riskLevel": "high",
            "probDepressed": 0.92,
            "probNonDepressed": 0.08,
            "timestamp": "2024-10-29T12:00:00",
            "processingTime": 0.234
        }
    """
    # Handle OPTIONS request for CORS
    if request.method == 'OPTIONS':
        return '', 200
    
    try:
        # Check if predictor is loaded
        if predictor is None:
            logger.error("Predictor not initialized")
            return jsonify({
                'error': 'Model not loaded. Please check server logs.',
                'status': 'error'
            }), 500
        
        # Get request data
        data = request.get_json()
        
        # Validate request
        if not data:
            logger.warning("No JSON data received")
            return jsonify({
                'error': 'No data provided. Send JSON with "text" field.',
                'status': 'error'
            }), 400
        
        if 'text' not in data:
            logger.warning("No text field in request")
            return jsonify({
                'error': 'Missing "text" field in request',
                'status': 'error'
            }), 400
        
        text = data['text'].strip()
        
        # Validate text length
        if len(text) < 10:
            logger.warning(f"Text too short: {len(text)} characters")
            return jsonify({
                'error': 'Text must be at least 10 characters long',
                'status': 'error',
                'textLength': len(text)
            }), 400
        
        if len(text) > 5000:
            logger.warning(f"Text too long: {len(text)} characters")
            return jsonify({
                'error': 'Text must be less than 5000 characters',
                'status': 'error',
                'textLength': len(text)
            }), 400
        
        # Log prediction request
        logger.info(f"Prediction request received - Text length: {len(text)} characters")
        
        # Make prediction
        start_time = datetime.now()
        result = predictor.predict(text)
        end_time = datetime.now()
        
        processing_time = (end_time - start_time).total_seconds()
        
        # Add timestamp and processing time
        result['timestamp'] = datetime.now().isoformat()
        result['processingTime'] = round(processing_time, 3)
        result['textLength'] = len(text)
        result['status'] = 'success'
        
        # Update statistics
        update_statistics(result)
        
        # Log success
        logger.info(f"✅ Prediction: {result['prediction']} | "
                   f"Confidence: {result['confidence']:.2%} | "
                   f"Risk: {result['riskLevel']} | "
                   f"Time: {processing_time:.3f}s")
        
        return jsonify(result), 200
    
    except ValueError as e:
        logger.error(f"Validation error: {str(e)}")
        return jsonify({
            'error': str(e),
            'status': 'error'
        }), 400
    
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({
            'error': 'An error occurred during prediction',
            'details': str(e),
            'status': 'error'
        }), 500


@app.route('/health', methods=['GET'])
def health():
    """
    Health check endpoint
    
    Returns:
        JSON with system health status
    """
    health_status = {
        'status': 'healthy' if predictor else 'unhealthy',
        'timestamp': datetime.now().isoformat(),
        'model_loaded': predictor is not None,
        'device': str(predictor.device) if predictor else 'N/A',
        'model_name': Config.MODEL_NAME,
        'max_length': Config.MAX_LENGTH,
        'uptime': 'running'
    }
    
    status_code = 200 if predictor else 503
    return jsonify(health_status), status_code


@app.route('/stats', methods=['GET'])
def stats():
    """
    Get prediction statistics
    
    Returns:
        JSON with usage statistics
    """
    stats_data = prediction_stats.copy()
    stats_data['timestamp'] = datetime.now().isoformat()
    return jsonify(stats_data), 200


@app.route('/model-info', methods=['GET'])
def model_info():
    """
    Get detailed model information
    
    Returns:
        JSON with model details
    """
    if predictor is None:
        return jsonify({'error': 'Model not loaded'}), 503
    
    info = {
        'model_name': Config.MODEL_NAME,
        'model_path': Config.MODEL_PATH,
        'device': str(predictor.device),
        'max_sequence_length': Config.MAX_LENGTH,
        'num_labels': 2,
        'labels': ['Non-Depressed', 'Depressed'],
        'total_parameters': predictor.get_model_parameters(),
        'model_size_mb': predictor.get_model_size(),
        'timestamp': datetime.now().isoformat()
    }
    return jsonify(info), 200


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def update_statistics(result):
    """
    Update global statistics after each prediction
    
    Args:
        result (dict): Prediction result
    """
    global prediction_stats
    
    # Increment total
    prediction_stats['total_predictions'] += 1
    
    # Update prediction counts
    if result['prediction'] == 'Depressed':
        prediction_stats['depressed_predictions'] += 1
    else:
        prediction_stats['non_depressed_predictions'] += 1
    
    # Update risk counts
    risk_level = result['riskLevel']
    if risk_level == 'high':
        prediction_stats['high_risk_count'] += 1
    elif risk_level == 'moderate':
        prediction_stats['moderate_risk_count'] += 1
    else:
        prediction_stats['low_risk_count'] += 1
    
    # Update average confidence (running average)
    total = prediction_stats['total_predictions']
    current_avg = prediction_stats['average_confidence']
    new_confidence = result['confidence']
    prediction_stats['average_confidence'] = (current_avg * (total - 1) + new_confidence) / total
    
    # Update last prediction time
    prediction_stats['last_prediction_time'] = datetime.now().isoformat()


# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({
        'error': 'Endpoint not found',
        'status': 'error',
        'available_endpoints': ['/predict', '/health', '/stats', '/model-info']
    }), 404


@app.errorhandler(405)
def method_not_allowed(error):
    """Handle 405 errors"""
    return jsonify({
        'error': 'Method not allowed',
        'status': 'error'
    }), 405


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    logger.error(f"Internal server error: {str(error)}")
    return jsonify({
        'error': 'Internal server error',
        'status': 'error'
    }), 500


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == '__main__':
    print("\n" + "="*70)
    print("🧠 MENTAL HEALTH PREDICTION API")
    print("="*70)
    print(f"📊 Model: {Config.MODEL_NAME}")
    print(f"🖥️  Device: {predictor.device if predictor else 'N/A'}")
    print(f"🌐 Server: http://{Config.HOST}:{Config.PORT}")
    print(f"📍 Endpoints:")
    print(f"   - POST /predict     → Make prediction")
    print(f"   - GET  /health      → Health check")
    print(f"   - GET  /stats       → Usage statistics")
    print(f"   - GET  /model-info  → Model information")
    print("="*70)
    print(f"✅ Server starting...")
    print(f"💡 Press CTRL+C to stop the server")
    print("="*70 + "\n")
    
    # Run Flask app
    app.run(
        host=Config.HOST,
        port=Config.PORT,
        debug=Config.DEBUG,
        threaded=True
    )