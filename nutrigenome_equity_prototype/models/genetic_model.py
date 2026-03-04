import os
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Union, Optional
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GeneticFeaturesModel:
    def __init__(self, model_name: str = 'Genetic_Features_model.pkl'):
        """Initialize the genetic features model and load the pre-trained model.
        
        Args:
            model_name: Name of the model file to load/save
        """
        # Set up model paths
        try:
            self.models_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models_saved'))
            os.makedirs(self.models_dir, exist_ok=True)
            self.model_path = os.path.join(self.models_dir, model_name)
            
            # Initialize model and scaler
            self.model = None
            self.feature_columns = None
            self.scaler = StandardScaler()
            self.fitted = False
            
            # Try to load existing model
            self.load_model()
            
        except Exception as e:
            logger.error(f"Error initializing GeneticFeaturesModel: {str(e)}")
            self.model = None
            self.fitted = False
        
    def load_genetic_data(self, x_path: str, y_path: Optional[str] = None) -> Union[Tuple[pd.DataFrame, pd.Series], pd.DataFrame]:
        """
        Load and preprocess genetic data from GWAS files.
        
        Args:
            x_path: Path to the SNP data file (x.txt)
            y_path: Optional path to the phenotype labels (y.txt)
            
        Returns:
            If y_path is provided: Tuple of (X, y) where X is the feature matrix and y are the labels
            If y_path is None: Just the processed feature matrix X
        """
        # Load SNP data
        X = pd.read_csv(x_path, sep='\t', index_col=0)
        
        # Encode genotypes
        X_encoded = self._encode_genotypes(X)
        
        # Store feature columns for later use
        if self.feature_columns is None:
            self.feature_columns = X_encoded.columns.tolist()
            
        # Fit scaler on first batch of data
        if not self.fitted:
            self.scaler.fit(X_encoded)
            self.fitted = True
            
        # Scale features
        X_scaled = self.scaler.transform(X_encoded)
        X_scaled = pd.DataFrame(X_scaled, columns=X_encoded.columns, index=X_encoded.index)
        
        if y_path is not None:
            # Load phenotype labels if provided
            y = pd.read_csv(y_path, sep='\t', header=None, index_col=0).squeeze()
            return X_scaled, y
            
        return X_scaled
    
    def _encode_genotypes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert genotype strings to numerical values."""
        # Define mapping for common genotypes
        genotype_map = {
            'AA': 0, 'Aa': 1, 'aA': 1, 'aa': 2,
            'GG': 0, 'Gg': 1, 'gG': 1, 'gg': 2,
            'TT': 0, 'Tt': 1, 'tT': 1, 'tt': 2,
            'CC': 0, 'Cc': 1, 'cC': 1, 'cc': 2,
            '--': -1, 'NA': -1, '': -1, np.nan: -1
        }
        
        # Apply mapping to all columns
        return df.apply(lambda col: col.map(genotype_map).fillna(-1).astype(int))
    
    def predict(self, X: Union[pd.DataFrame, Dict[str, str]], return_proba: bool = False) -> Dict:
        """
        Make predictions using the loaded model.
        
        Args:
            X: Either a DataFrame of SNP data or a dictionary of {snp_id: genotype}
            return_proba: Whether to return prediction probabilities
            
        Returns:
            Dictionary containing predictions and additional information
        """
        if isinstance(X, dict):
            # Convert dictionary to DataFrame
            X_df = pd.DataFrame([X])
        else:
            X_df = X.copy()
            
        # Ensure we have all required columns
        if self.feature_columns is not None:
            X_df = X_df.reindex(columns=self.feature_columns, fill_value=-1)
        
        # Scale features
        X_scaled = self.scaler.transform(X_df)
        
        # Make predictions
        prediction = self.model.predict(X_scaled)
        
        # Prepare result
        result = {
            'prediction': int(prediction[0]),
            'risk_level': self._get_risk_level(prediction[0]),
        }
        
        # Add probabilities if available and requested
        if return_proba and hasattr(self.model, 'predict_proba'):
            proba = self.model.predict_proba(X_scaled)[0]
            result['probability'] = float(max(proba))
            result['class_probabilities'] = {str(i): float(p) for i, p in enumerate(proba)}
        
        # Add interpretation if this is a single prediction
        if isinstance(X, dict):
            result.update(self._generate_interpretation(X, result))
            
        return result
    
    def _get_risk_level(self, prediction: int) -> str:
        """Convert numeric prediction to risk level."""
        if prediction == 0:
            return 'Low'
        elif prediction == 1:
            return 'Moderate'
        else:
            return 'High'
    
    def _generate_interpretation(self, snps: Dict[str, str], prediction: Dict) -> Dict:
        """Generate human-readable interpretation of the prediction."""
        # This is a simplified example - you would expand this with domain knowledge
        risk_snps = []
        for snp_id, genotype in snps.items():
            if snp_id in ['rs9939609', 'rs1421085']:  # Example FTO gene SNPs
                risk_snps.append(f"{snp_id}({genotype})")
        
        interpretation = []
        if risk_snps:
            interpretation.append(f"Variants in {', '.join(risk_snps)} suggest "
                               f"{'increased' if prediction['risk_level'] != 'Low' else 'reduced'} "
                               "genetic risk for metabolic conditions.")
        
        # Add dietary recommendations based on risk level
        recommendations = {
            'Low': "Maintain current balanced diet with emphasis on whole foods.",
            'Moderate': "Consider reducing processed foods and increasing fiber intake.",
            'High': "Consult with a dietitian for personalized nutrition planning. "
                   "Focus on whole, unprocessed foods and monitor metabolic markers."
        }
        
        return {
            'interpretation': ' '.join(interpretation) if interpretation else 'No significant risk variants detected.',
            'recommendation': recommendations[prediction['risk_level']]
        }
    
    def evaluate(self, X: pd.DataFrame, y_true: pd.Series) -> Dict:
        """Evaluate model performance and return metrics."""
        y_pred = self.model.predict(X)
        
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'classification_report': classification_report(y_true, y_pred, output_dict=True),
            'sample_predictions': [
                self._get_interpreted_prediction(X.iloc[i], y_pred[i]) 
                for i in range(min(3, len(X)))
            ]
        }
    
    def _get_interpreted_prediction(self, x: pd.Series, y_pred: int) -> Dict:
        """Get interpreted prediction for a single sample."""
        pred = self.predict(x.to_dict(), return_proba=True)
        pred['sample_snps'] = {k: v for k, v in x.items() if v != -1 and k in self.feature_columns}
        return pred
    
    def get_feature_importance(self, top_n: int = 10) -> Optional[pd.DataFrame]:
        """Get top N most important features if available."""
        if hasattr(self.model, 'feature_importances_'):
            return pd.DataFrame({
                'snp': self.feature_columns,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False).head(top_n)
        return None
        
    def save_model(self, path: Optional[str] = None) -> str:
        """
        Save the trained model, scaler, and metadata to disk.
        
        Args:
            path: Optional path to save the model. If None, uses the default path.
            
        Returns:
            Path where the model was saved
        """
        if path is None:
            path = os.path.join(os.path.dirname(__file__), '..', 'models_saved', 'Genetic_Features_model.pkl')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({
            'model': self.model,
            'feature_columns': self.feature_columns,
            'scaler': self.scaler
        }, path)
        print(f"✅ Model saved successfully to {path}")
        return path

    def load_model(self, path: Optional[str] = None) -> bool:
        """
        Load a trained model, scaler, and feature columns from disk.
        
        Args:
            path: Optional path to load the model from. If None, uses the default path.
            
        Returns:
            bool: True if model was loaded successfully, False otherwise
        """
        try:
            if path is None:
                path = os.path.join(os.path.dirname(__file__), '..', 'models_saved', 'Genetic_Features_model.pkl')
            
            if not os.path.exists(path):
                print("⚠️ No saved model found, continuing with fallback model.")
                self.model = None
                return False
                
            data = joblib.load(path)
            self.model = data['model']
            self.feature_columns = data['feature_columns']
            self.scaler = data['scaler']
            self.fitted = True
            print(f"✅ Model loaded successfully from {path}")
            return True
            
        except Exception as e:
            print(f"❌ Error loading model from {path}: {str(e)}")
            self.model = None
            return False


if __name__ == "__main__":
    # Example usage
    model = GeneticFeaturesModel()
    
    # After training your model, save it:
    # model.model = your_trained_model  # Set your trained model here
    # model.feature_columns = your_feature_columns  # Set your feature columns
    # model.fitted = True
    # model.save_model()  # This will save to the default location
    
    # Load and process data
    try:
        X, y = model.load_genetic_data('data/x.txt', 'data/y.txt')
        
        # Make predictions on the entire dataset
        predictions = model.model.predict(X)
        
        # Evaluate model
        metrics = model.evaluate(X, y)
        print(f"\nModel Evaluation:")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        
        # Show feature importance
        feature_importance = model.get_feature_importance()
        if feature_importance is not None:
            print("\nTop 10 Most Important Variants:")
            print(feature_importance)
        
        # Show sample predictions
        print("\nSample Predictions:")
        for i, pred in enumerate(metrics['sample_predictions']):
            print(f"\nSample {i+1}:")
            print(f"- Risk Level: {pred['risk_level']}")
            if 'probability' in pred:
                print(f"- Confidence: {pred['probability']:.2f}")
            print(f"- Interpretation: {pred.get('interpretation', 'N/A')}")
            
    except Exception as e:
        print(f"Error: {str(e)}")
        print("Please ensure the data files (x.txt and y.txt) are in the data/ directory.")
