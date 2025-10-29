# ============================================================================
# FILE 3: config.py
# Configuration file - All settings in one place
# ============================================================================

"""
Configuration for Mental Health Prediction API

All settings and constants are defined here.
Edit this file to customize the API behavior.
"""

import os
from pathlib import Path


class Config:
    """
    Configuration class for the Mental Health Prediction System
    
    Attributes:
        Model Settings:
            - MODEL_PATH: Path to trained model file
            - MODEL_NAME: Pre-trained BERT model name
            - MAX_LENGTH: Maximum sequence length for BERT
        
        Server Settings:
            - HOST: Server host address
            - PORT: Server port number
            - DEBUG: Debug mode (True/False)
        
        API Settings:
            - RATE_LIMIT: API rate limiting
            - CORS_ORIGINS: Allowed CORS origins
        
        Text Validation:
            - MIN_TEXT_LENGTH: Minimum text length for prediction
            - MAX_TEXT_LENGTH: Maximum text length for prediction
    """
    
    # ========================================================================
    # MODEL SETTINGS
    # ========================================================================
    
    # Path to your trained model (update this!)
    MODEL_PATH = 'best_model.pt'
    
    # Pre-trained BERT model name
    MODEL_NAME = 'bert-base-uncased'
    
    # Maximum sequence length for BERT input
    MAX_LENGTH = 128
    
    # Number of output labels (binary classification)
    NUM_LABELS = 2
    
    # Label names
    LABELS = ['Non-Depressed', 'Depressed']
    
    
    # ========================================================================
    # SERVER SETTINGS
    # ========================================================================
    
    # Server host (0.0.0.0 for all interfaces, localhost for local only)
    HOST = '0.0.0.0'
    
    # Server port
    PORT = 5000
    
    # Debug mode (set to False in production)
    DEBUG = True
    
    # Threading mode
    THREADED = True
    
    
    # ========================================================================
    # API SETTINGS
    # ========================================================================
    
    # API version
    API_VERSION = '1.0.0'
    
    # API name
    API_NAME = 'Mental Health Prediction API'
    
    # API description
    API_DESCRIPTION = 'BERT-based depression detection from text'
    
    # Enable request logging
    LOG_REQUESTS = True
    
    # Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    LOG_LEVEL = 'INFO'
    
    
    # ========================================================================
    # CORS SETTINGS
    # ========================================================================
    
    # Allowed CORS origins (use ['*'] for all origins in development)
    CORS_ORIGINS = ['*']
    
    # Allowed HTTP methods
    CORS_METHODS = ['GET', 'POST', 'OPTIONS']
    
    # Allowed headers
    CORS_HEADERS = ['Content-Type', 'Authorization']
    
    
    # ========================================================================
    # TEXT VALIDATION SETTINGS
    # ========================================================================
    
    # Minimum text length (characters)
    MIN_TEXT_LENGTH = 10
    
    # Maximum text length (characters)
    MAX_TEXT_LENGTH = 5000
    
    # Warning threshold for text length
    WARNING_TEXT_LENGTH = 1000
    
    
    # ========================================================================
    # PREDICTION SETTINGS
    # ========================================================================
    
    # Risk level thresholds
    HIGH_RISK_THRESHOLD = 0.9      # Confidence > 90% = High risk
    MODERATE_RISK_THRESHOLD = 0.7   # Confidence > 70% = Moderate risk
    # Below 70% = Low risk
    
    # Confidence display precision (decimal places)
    CONFIDENCE_PRECISION = 4
    
    
    # ========================================================================
    # RATE LIMITING (optional - requires flask-limiter)
    # ========================================================================
    
    # Enable rate limiting
    ENABLE_RATE_LIMIT = False
    
    # Rate limit: requests per minute
    RATE_LIMIT_PER_MINUTE = 30
    
    # Rate limit: requests per hour
    RATE_LIMIT_PER_HOUR = 300
    
    
    # ========================================================================
    # CACHING (optional - for performance)
    # ========================================================================
    
    # Enable prediction caching
    ENABLE_CACHE = False
    
    # Cache timeout (seconds)
    CACHE_TIMEOUT = 3600  # 1 hour
    
    # Maximum cache size (number of predictions)
    MAX_CACHE_SIZE = 1000
    
    
    # ========================================================================
    # SECURITY SETTINGS
    # ========================================================================
    
    # Enable API key authentication (set to True for production)
    REQUIRE_API_KEY = False
    
    # API key (change this in production!)
    API_KEY = 'your-secret-api-key-change-this'
    
    # API key header name
    API_KEY_HEADER = 'X-API-Key'
    
    # Enable request validation
    VALIDATE_REQUESTS = True
    
    # Maximum request size (bytes)
    MAX_CONTENT_LENGTH = 1024 * 1024  # 1 MB
    
    
    # ========================================================================
    # DATABASE SETTINGS (optional - for storing predictions)
    # ========================================================================
    
    # Enable database logging
    ENABLE_DB_LOGGING = False
    
    # Database URL (SQLite by default)
    DATABASE_URL = 'sqlite:///predictions.db'
    
    
    # ========================================================================
    # PATHS AND DIRECTORIES
    # ========================================================================
    
    # Base directory
    BASE_DIR = Path(__file__).parent
    
    # Models directory
    MODELS_DIR = BASE_DIR / 'models'
    
    # Logs directory
    LOGS_DIR = BASE_DIR / 'logs'
    
    # Create directories if they don't exist
    LOGS_DIR.mkdir(exist_ok=True)
    
    # Log file path
    LOG_FILE = LOGS_DIR / 'api.log'
    
    
    # ========================================================================
    # RESPONSE MESSAGES
    # ========================================================================
    
    MESSAGES = {
        'success': 'Prediction completed successfully',
        'error_no_text': 'No text provided in request',
        'error_short_text': f'Text must be at least {MIN_TEXT_LENGTH} characters',
        'error_long_text': f'Text must be less than {MAX_TEXT_LENGTH} characters',
        'error_model_not_loaded': 'Model not loaded. Please check server logs.',
        'error_prediction_failed': 'Prediction failed. Please try again.',
        'error_invalid_api_key': 'Invalid API key',
        'error_rate_limit': 'Rate limit exceeded. Please try again later.'
    }
    
    
    # ========================================================================
    # RISK LEVEL DESCRIPTIONS
    # ========================================================================
    
    RISK_DESCRIPTIONS = {
        'high': 'The analysis indicates significant signs that warrant professional attention. '
                'Please consider reaching out to a mental health professional.',
        
        'moderate': 'The analysis shows some concerning patterns. '
                    'It may be helpful to talk to someone you trust or consider professional support.',
        
        'low': 'The analysis suggests positive mental well-being. '
               'Continue maintaining healthy habits and stay connected with supportive people.'
    }
    
    
    # ========================================================================
    # HELP RESOURCES (optional - to include in responses)
    # ========================================================================
    
    HELP_RESOURCES = {
        'crisis_hotline': '988 (US National Suicide Prevention Lifeline)',
        'crisis_text': 'Text HOME to 741741 (Crisis Text Line)',
        'international': 'https://findahelpline.com',
        'disclaimer': 'This tool is for educational purposes only and should not replace '
                     'professional mental health diagnosis or treatment.'
    }
    
    
    # ========================================================================
    # METHODS
    # ========================================================================
    
    @classmethod
    def validate(cls):
        """
        Validate configuration settings
        
        Raises:
            ValueError: If configuration is invalid
        """
        # Check if model file exists
        if not os.path.exists(cls.MODEL_PATH):
            raise ValueError(
                f"Model file not found: {cls.MODEL_PATH}\n"
                f"Please train your model first or update MODEL_PATH in config.py"
            )
        
        # Validate thresholds
        if not (0 < cls.HIGH_RISK_THRESHOLD <= 1):
            raise ValueError("HIGH_RISK_THRESHOLD must be between 0 and 1")
        
        if not (0 < cls.MODERATE_RISK_THRESHOLD <= 1):
            raise ValueError("MODERATE_RISK_THRESHOLD must be between 0 and 1")
        
        if cls.MODERATE_RISK_THRESHOLD >= cls.HIGH_RISK_THRESHOLD:
            raise ValueError("MODERATE_RISK_THRESHOLD must be less than HIGH_RISK_THRESHOLD")
        
        # Validate text lengths
        if cls.MIN_TEXT_LENGTH <= 0:
            raise ValueError("MIN_TEXT_LENGTH must be positive")
        
        if cls.MAX_TEXT_LENGTH <= cls.MIN_TEXT_LENGTH:
            raise ValueError("MAX_TEXT_LENGTH must be greater than MIN_TEXT_LENGTH")
        
        return True
    
    
    @classmethod
    def display(cls):
        """Display configuration settings"""
        print("\n" + "="*70)
        print("CONFIGURATION SETTINGS")
        print("="*70)
        print(f"📊 Model Settings:")
        print(f"   Model Name: {cls.MODEL_NAME}")
        print(f"   Model Path: {cls.MODEL_PATH}")
        print(f"   Max Length: {cls.MAX_LENGTH}")
        print(f"\n🌐 Server Settings:")
        print(f"   Host: {cls.HOST}")
        print(f"   Port: {cls.PORT}")
        print(f"   Debug: {cls.DEBUG}")
        print(f"\n🔒 Security:")
        print(f"   API Key Required: {cls.REQUIRE_API_KEY}")
        print(f"   Rate Limiting: {cls.ENABLE_RATE_LIMIT}")
        print(f"\n📏 Text Validation:")
        print(f"   Min Length: {cls.MIN_TEXT_LENGTH} chars")
        print(f"   Max Length: {cls.MAX_TEXT_LENGTH} chars")
        print("="*70 + "\n")
    
    
    @classmethod
    def get_dict(cls):
        """
        Get configuration as dictionary
        
        Returns:
            dict: Configuration settings
        """
        return {
            'model': {
                'name': cls.MODEL_NAME,
                'path': cls.MODEL_PATH,
                'max_length': cls.MAX_LENGTH,
                'num_labels': cls.NUM_LABELS
            },
            'server': {
                'host': cls.HOST,
                'port': cls.PORT,
                'debug': cls.DEBUG
            },
            'api': {
                'version': cls.API_VERSION,
                'name': cls.API_NAME
            },
            'validation': {
                'min_text_length': cls.MIN_TEXT_LENGTH,
                'max_text_length': cls.MAX_TEXT_LENGTH
            }
        }


# ============================================================================
# ENVIRONMENT-SPECIFIC CONFIGURATIONS
# ============================================================================

class DevelopmentConfig(Config):
    """Development environment configuration"""
    DEBUG = True
    LOG_LEVEL = 'DEBUG'
    ENABLE_RATE_LIMIT = False


class ProductionConfig(Config):
    """Production environment configuration"""
    DEBUG = False
    LOG_LEVEL = 'WARNING'
    ENABLE_RATE_LIMIT = True
    REQUIRE_API_KEY = True
    HOST = '0.0.0.0'


class TestingConfig(Config):
    """Testing environment configuration"""
    DEBUG = True
    LOG_LEVEL = 'DEBUG'
    ENABLE_RATE_LIMIT = False


# ============================================================================
# CONFIGURATION SELECTOR
# ============================================================================

def get_config():
    """
    Get configuration based on environment
    
    Returns:
        Config: Configuration class
    """
    env = os.getenv('FLASK_ENV', 'development').lower()
    
    config_map = {
        'development': DevelopmentConfig,
        'production': ProductionConfig,
        'testing': TestingConfig
    }
    
    return config_map.get(env, DevelopmentConfig)


# ============================================================================
# MAIN - For testing
# ============================================================================

if __name__ == '__main__':
    # Display configuration
    Config.display()
    
    # Validate configuration
    try:
        Config.validate()
        print("✅ Configuration is valid")
    except ValueError as e:
        print(f"❌ Configuration error: {e}")