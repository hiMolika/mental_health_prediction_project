# ============================================================================
# FILE: predictor.py
# BERT Model Handler - Loads model and makes predictions
# ============================================================================

"""
MentalHealthPredictor Class

Handles all model operations:
- Loading BERT model and tokenizer
- Making predictions
- Processing results
- Model information

Usage:
    predictor = MentalHealthPredictor()
    result = predictor.predict("I feel hopeless...")
"""

import torch
from transformers import BertTokenizer, BertForSequenceClassification
import logging
import os
from typing import Dict, Any

logger = logging.getLogger(__name__)


class MentalHealthPredictor:
    """
    Mental Health Predictor using BERT model
    
    Attributes:
        model_path (str): Path to trained model weights
        model_name (str): Name of pre-trained BERT model
        device (torch.device): Device to run model on (CPU/GPU)
        tokenizer: BERT tokenizer
        model: BERT model for classification
    """
    
    def __init__(self, model_path: str = 'best_model.pt', 
                 model_name: str = 'bert-base-uncased', 
                 max_length: int = 128):
        """
        Initialize predictor with model
        
        Args:
            model_path (str): Path to trained model weights
            model_name (str): Pre-trained BERT model name
            max_length (int): Maximum sequence length
        """
        self.model_path = model_path
        self.model_name = model_name
        self.max_length = max_length
        
        # Check if model file exists
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model file not found at: {model_path}\n"
                f"Please ensure you have trained the model and saved it as '{model_path}'"
            )
        
        # Set device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Load tokenizer
        logger.info(f"Loading tokenizer: {model_name}")
        try:
            self.tokenizer = BertTokenizer.from_pretrained(model_name)
            logger.info("✅ Tokenizer loaded successfully")
        except Exception as e:
            logger.error(f"❌ Failed to load tokenizer: {str(e)}")
            raise
        
        # Load model
        logger.info(f"Loading model from: {model_path}")
        try:
            self.model = BertForSequenceClassification.from_pretrained(
                model_name,
                num_labels=2
            )
            
            # Load trained weights
            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            
            # Move model to device
            self.model = self.model.to(self.device)
            
            # Set to evaluation mode
            self.model.eval()
            
            logger.info("✅ Model loaded successfully")
            logger.info(f"   Parameters: {self.get_model_parameters():,}")
            logger.info(f"   Size: {self.get_model_size():.2f} MB")
            
        except Exception as e:
            logger.error(f"❌ Failed to load model: {str(e)}")
            raise
    
    
    def predict(self, text: str) -> Dict[str, Any]:
        """
        Make prediction on input text
        
        Args:
            text (str): Input text to analyze
            
        Returns:
            dict: Prediction results containing:
                - prediction (str): 'Depressed' or 'Non-Depressed'
                - confidence (float): Confidence score (0-1)
                - riskLevel (str): 'high', 'moderate', or 'low'
                - probDepressed (float): Probability of depression (0-1)
                - probNonDepressed (float): Probability of non-depression (0-1)
        
        Raises:
            ValueError: If text is invalid
        """
        # Validate input
        if not text or not isinstance(text, str):
            raise ValueError("Text must be a non-empty string")
        
        text = text.strip()
        
        if len(text) < 10:
            raise ValueError("Text must be at least 10 characters long")
        
        # Tokenize text
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        # Move tensors to device
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        # Make prediction
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)
            pred_class = torch.argmax(probs, dim=1).item()
            confidence = probs[0][pred_class].item()
        
        # Get probabilities
        prob_non_depressed = probs[0][0].item()
        prob_depressed = probs[0][1].item()
        
        # Determine prediction and risk level
        if pred_class == 1:  # Depressed
            prediction = "Depressed"
            
            # Determine risk level based on confidence
            if confidence > 0.9:
                risk_level = "high"
            elif confidence > 0.7:
                risk_level = "moderate"
            else:
                risk_level = "low"
        else:  # Non-Depressed
            prediction = "Non-Depressed"
            risk_level = "low"
        
        # Return results
        result = {
            'prediction': prediction,
            'confidence': round(confidence, 4),
            'riskLevel': risk_level,
            'probDepressed': round(prob_depressed, 4),
            'probNonDepressed': round(prob_non_depressed, 4)
        }
        
        logger.debug(f"Prediction: {prediction} | Confidence: {confidence:.4f}")
        
        return result
    
    
    def predict_batch(self, texts: list) -> list:
        """
        Make predictions on multiple texts
        
        Args:
            texts (list): List of text strings
            
        Returns:
            list: List of prediction results
        """
        results = []
        for text in texts:
            try:
                result = self.predict(text)
                results.append(result)
            except Exception as e:
                logger.error(f"Error predicting text: {str(e)}")
                results.append({
                    'error': str(e),
                    'text': text[:50] + '...' if len(text) > 50 else text
                })
        return results
    
    
    def get_model_parameters(self) -> int:
        """
        Get total number of model parameters
        
        Returns:
            int: Total number of parameters
        """
        return sum(p.numel() for p in self.model.parameters())
    
    
    def get_trainable_parameters(self) -> int:
        """
        Get number of trainable parameters
        
        Returns:
            int: Number of trainable parameters
        """
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
    
    
    def get_model_size(self) -> float:
        """
        Get model size in MB
        
        Returns:
            float: Model size in megabytes
        """
        param_size = sum(p.nelement() * p.element_size() for p in self.model.parameters())
        buffer_size = sum(b.nelement() * b.element_size() for b in self.model.buffers())
        total_size = (param_size + buffer_size) / (1024 ** 2)  # Convert to MB
        return round(total_size, 2)
    
    
    def get_device_info(self) -> Dict[str, Any]:
        """
        Get device information
        
        Returns:
            dict: Device information
        """
        info = {
            'device_type': self.device.type,
            'device_name': str(self.device)
        }
        
        if self.device.type == 'cuda':
            info['cuda_available'] = torch.cuda.is_available()
            info['cuda_device_count'] = torch.cuda.device_count()
            info['cuda_device_name'] = torch.cuda.get_device_name(0)
            info['cuda_memory_allocated'] = f"{torch.cuda.memory_allocated(0) / 1024**2:.2f} MB"
            info['cuda_memory_cached'] = f"{torch.cuda.memory_reserved(0) / 1024**2:.2f} MB"
        
        return info
    
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get comprehensive model information
        
        Returns:
            dict: Model information
        """
        return {
            'model_name': self.model_name,
            'model_path': self.model_path,
            'max_length': self.max_length,
            'total_parameters': self.get_model_parameters(),
            'trainable_parameters': self.get_trainable_parameters(),
            'model_size_mb': self.get_model_size(),
            'device': self.get_device_info(),
            'num_labels': 2,
            'labels': ['Non-Depressed', 'Depressed']
        }
    
    
    def __repr__(self) -> str:
        """String representation of predictor"""
        return (
            f"MentalHealthPredictor("
            f"model={self.model_name}, "
            f"device={self.device}, "
            f"parameters={self.get_model_parameters():,})"
        )
    
    
    def __str__(self) -> str:
        """Human-readable string representation"""
        return (
            f"Mental Health Predictor\n"
            f"  Model: {self.model_name}\n"
            f"  Device: {self.device}\n"
            f"  Parameters: {self.get_model_parameters():,}\n"
            f"  Size: {self.get_model_size()} MB"
        )


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def load_predictor(model_path: str = 'best_model.pt', 
                   model_name: str = 'bert-base-uncased') -> MentalHealthPredictor:
    """
    Convenience function to load predictor
    
    Args:
        model_path (str): Path to model weights
        model_name (str): Pre-trained model name
        
    Returns:
        MentalHealthPredictor: Initialized predictor
    """
    try:
        predictor = MentalHealthPredictor(
            model_path=model_path,
            model_name=model_name
        )
        return predictor
    except Exception as e:
        logger.error(f"Failed to load predictor: {str(e)}")
        raise


def test_predictor():
    """
    Test function for predictor
    """
    print("Testing MentalHealthPredictor...")
    print("="*60)
    
    try:
        # Initialize predictor
        predictor = MentalHealthPredictor()
        print(f"✅ Predictor initialized")
        print(f"   {predictor}")
        print()
        
        # Test samples
        test_texts = [
            "I feel so hopeless and alone. Every day is a struggle.",
            "Had an amazing day! Feeling grateful and happy.",
            "I can't sleep anymore. Everything feels overwhelming."
        ]
        
        print("Testing predictions:")
        print("-"*60)
        
        for i, text in enumerate(test_texts, 1):
            print(f"\nTest {i}: {text[:50]}...")
            result = predictor.predict(text)
            print(f"  Prediction: {result['prediction']}")
            print(f"  Confidence: {result['confidence']:.2%}")
            print(f"  Risk Level: {result['riskLevel']}")
        
        print("\n" + "="*60)
        print("✅ All tests passed!")
        
    except Exception as e:
        print(f"\n❌ Test failed: {str(e)}")


# ============================================================================
# MAIN - For testing
# ============================================================================

if __name__ == '__main__':
    # Run test
    test_predictor()