"""
Fraud Detection Model
Machine Learning based fraud detection using Isolation Forest
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class FraudDetector:
    """
    Credit Card Fraud Detection using Isolation Forest Algorithm
    """
    
    def __init__(self):
        self.model = IsolationForest(
            n_estimators=100,
            contamination=0.05,  # Expected fraud rate ~5%
            random_state=42,
            n_jobs=-1
        )
        self.scaler = StandardScaler()
    
    def analyze_csv(self, filepath):
        """
        Analyze a CSV file for fraudulent transactions
        
        Expected CSV columns (flexible):
        - Amount/amount/AMOUNT or similar
        - Can include: Time, V1-V28 (PCA features), Class, etc.
        """
        try:
            # Read CSV file
            df = pd.read_csv(filepath)
            
            if df.empty:
                return {'success': False, 'error': 'CSV file is empty'}
            
            # Store original data
            original_df = df.copy()
            
            # Find amount column
            amount_col = self._find_column(df, ['amount', 'Amount', 'AMOUNT', 'amt', 'value', 'Value'])
            
            # Check if dataset has 'Class' column (labeled data like Kaggle dataset)
            has_labels = 'Class' in df.columns or 'class' in df.columns or 'is_fraud' in df.columns
            
            if has_labels:
                # Use existing labels
                results = self._analyze_labeled_data(df, original_df, amount_col)
            else:
                # Use ML model for detection
                results = self._analyze_unlabeled_data(df, original_df, amount_col)
            
            return results
            
        except pd.errors.EmptyDataError:
            return {'success': False, 'error': 'CSV file is empty or corrupted'}
        except Exception as e:
            return {'success': False, 'error': f'Error processing file: {str(e)}'}
    
    def _find_column(self, df, possible_names):
        """Find column by checking possible names"""
        for name in possible_names:
            if name in df.columns:
                return name
            # Check case-insensitive
            for col in df.columns:
                if col.lower() == name.lower():
                    return col
        return None
    
    def _analyze_labeled_data(self, df, original_df, amount_col):
        """Analyze data that already has fraud labels"""
        
        # Find the label column
        label_col = None
        for col in ['Class', 'class', 'is_fraud', 'isFraud', 'fraud']:
            if col in df.columns:
                label_col = col
                break
        
        if label_col is None:
            return self._analyze_unlabeled_data(df, original_df, amount_col)
        
        # Get fraud and legitimate transactions
        frauds = df[df[label_col] == 1]
        legitimate = df[df[label_col] == 0]
        
        total = len(df)
        fraud_count = len(frauds)
        legitimate_count = len(legitimate)
        fraud_percentage = round((fraud_count / total) * 100, 2) if total > 0 else 0
        
        # Prepare fraud details
        fraud_list = []
        for idx, row in frauds.iterrows():
            amount = row[amount_col] if amount_col else 0
            fraud_list.append({
                'transaction_id': f'TXN_{idx}',
                'amount': round(float(amount), 2),
                'probability': 100.0  # Labeled as fraud
            })
        
        # Calculate total fraud amount
        total_fraud_amount = frauds[amount_col].sum() if amount_col else 0
        
        return {
            'success': True,
            'total_transactions': total,
            'fraud_count': fraud_count,
            'legitimate_count': legitimate_count,
            'fraud_percentage': fraud_percentage,
            'frauds': fraud_list,
            'total_fraud_amount': round(float(total_fraud_amount), 2)
        }
    
    def _analyze_unlabeled_data(self, df, original_df, amount_col):
        """Analyze unlabeled data using ML model"""
        
        # Select numeric columns for analysis
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_cols) == 0:
            return {'success': False, 'error': 'No numeric columns found in CSV'}
        
        # Prepare features
        features_df = df[numeric_cols].copy()
        
        # Handle missing values
        features_df = features_df.fillna(features_df.median())
        
        # Handle infinite values
        features_df = features_df.replace([np.inf, -np.inf], np.nan)
        features_df = features_df.fillna(features_df.median())
        
        # Scale features
        scaled_features = self.scaler.fit_transform(features_df)
        
        # Train and predict using Isolation Forest
        self.model.fit(scaled_features)
        predictions = self.model.predict(scaled_features)
        scores = self.model.decision_function(scaled_features)
        
        # Convert predictions: -1 (anomaly/fraud) -> 1, 1 (normal) -> 0
        fraud_labels = np.where(predictions == -1, 1, 0)
        
        # Calculate fraud probability (normalized score)
        min_score = scores.min()
        max_score = scores.max()
        if max_score != min_score:
            fraud_probability = 1 - ((scores - min_score) / (max_score - min_score))
        else:
            fraud_probability = np.zeros_like(scores)
        
        fraud_probability = fraud_probability * 100  # Convert to percentage
        
        # Add results to dataframe
        df['is_fraud'] = fraud_labels
        df['fraud_probability'] = fraud_probability
        
        # Get statistics
        total = len(df)
        fraud_count = int(fraud_labels.sum())
        legitimate_count = total - fraud_count
        fraud_percentage = round((fraud_count / total) * 100, 2) if total > 0 else 0
        
        # Get fraud transactions
        frauds_df = df[df['is_fraud'] == 1].copy()
        
        fraud_list = []
        for idx, row in frauds_df.iterrows():
            amount = row[amount_col] if amount_col and amount_col in row else 0
            fraud_list.append({
                'transaction_id': f'TXN_{idx}',
                'amount': round(float(amount), 2),
                'probability': round(float(row['fraud_probability']), 2)
            })
        
        # Sort by probability (highest first)
        fraud_list.sort(key=lambda x: x['probability'], reverse=True)
        
        # Calculate total fraud amount
        if amount_col and amount_col in frauds_df.columns:
            total_fraud_amount = frauds_df[amount_col].sum()
        else:
            total_fraud_amount = 0
        
        return {
            'success': True,
            'total_transactions': total,
            'fraud_count': fraud_count,
            'legitimate_count': legitimate_count,
            'fraud_percentage': fraud_percentage,
            'frauds': fraud_list,
            'total_fraud_amount': round(float(total_fraud_amount), 2)
        }
    
    def detect_single_transaction(self, transaction_data):
        """
        Detect if a single transaction is fraudulent
        
        Args:
            transaction_data: dict with transaction features
        
        Returns:
            dict with prediction results
        """
        try:
            # Convert to dataframe
            df = pd.DataFrame([transaction_data])
            
            # Get numeric columns
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            features = df[numeric_cols].values
            
            # Scale
            scaled = self.scaler.transform(features)
            
            # Predict
            prediction = self.model.predict(scaled)[0]
            score = self.model.decision_function(scaled)[0]
            
            is_fraud = prediction == -1
            
            return {
                'is_fraud': bool(is_fraud),
                'confidence': abs(score),
                'message': 'Fraudulent Transaction Detected!' if is_fraud else 'Transaction appears legitimate'
            }
        except Exception as e:
            return {'error': str(e)}


# For testing
if __name__ == '__main__':
    detector = FraudDetector()
    print("Fraud Detector initialized successfully!")
    print("Ready to analyze CSV files.")