import os
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import HashingVectorizer
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import logging
import re
import sys
import json
from pathlib import Path

VALID_NUCLEOTIDES = "ACGUT"
MIN_SAMPLES_PER_CLASS = 10
N_ESTIMATORS = 500
MAX_DEPTH = None
RANDOM_STATE = 42
FEATURE_SIZE = 2**20

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("virus_classifier.log"),
        logging.StreamHandler()
    ]
)

def clean_sequence(sequence):
    if not isinstance(sequence, str) or len(sequence) == 0:
        return ""
    
    cleaned = ''.join([c.upper() for c in sequence if c.upper() in "ACGUTN"])
    
    cleaned = re.sub(r'[^ACGUT]', 'N', cleaned)
    
    cleaned = re.sub(r'N{3,}', '', cleaned)
    
    return cleaned

def kmer_featurization(sequences, k_size, feature_size=FEATURE_SIZE):
    vectorizer = HashingVectorizer(
        n_features=feature_size,
        analyzer='char',
        ngram_range=(k_size, k_size),
        alternate_sign=False
    )
    
    X = vectorizer.transform(sequences)
    
    return X

def detect_label_conflicts(sequences, labels):
    seq_dict = {}
    conflicts = []
    
    for i, (seq, label) in enumerate(zip(sequences, labels)):
        if len(seq) == 0:
            continue
            
        if seq in seq_dict:
            if seq_dict[seq] != label:
                conflicts.append(i)
                logging.warning(f"Label conflict detected: Position {i} Sequence '{seq[:20]}...' Label '{label}' vs '{seq_dict[seq]}'")
        else:
            seq_dict[seq] = label
    
    return conflicts

def load_data(file_path, sequence_column, label_column=None, min_k=5):
    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        if not file_path.lower().endswith(('.xlsx', '.xls')):
            raise ValueError("Only Excel files (.xlsx, .xls) are supported")
        
        df = pd.read_excel(file_path)
        logging.info(f"Successfully loaded data: {file_path}")
        logging.info(f"Data contains {len(df)} records")
        
        if sequence_column not in df.columns:
            raise ValueError(f"Missing sequence column '{sequence_column}' in data file")
        
        sequences = [clean_sequence(seq) for seq in df[sequence_column]]
        
        valid_indices = [i for i, seq in enumerate(sequences) if len(seq) > min_k]
        sequences = [sequences[i] for i in valid_indices]
        
        labels = None
        if label_column:
            if label_column not in df.columns:
                raise ValueError(f"Missing label column '{label_column}' in data file")
            labels = df[label_column].tolist()
            labels = [labels[i] for i in valid_indices]
        
        logging.info(f"Processed dataset size: {len(sequences)}")
        
        return sequences, labels
        
    except Exception as e:
        logging.error(f"Data loading failed: {str(e)}")
        raise

def train_random_forest_classifier(sequences, labels, k_size=11, output_dir="."):
    conflict_indices = detect_label_conflicts(sequences, labels)
    if conflict_indices:
        valid_indices = [i for i in range(len(sequences)) if i not in conflict_indices]
        sequences = [sequences[i] for i in valid_indices]
        labels = [labels[i] for i in valid_indices]
        logging.warning(f"Removed {len(conflict_indices)} sequences with label conflicts")
    
    logging.info(f"Using k-mer size: {k_size}")
    
    logging.info("Starting feature extraction...")
    X = kmer_featurization(sequences, k_size)
    logging.info(f"Feature matrix shape: {X.shape}")
    
    le = LabelEncoder()
    y = le.fit_transform(labels)
    logging.info(f"Number of classes: {len(le.classes_)}")
    logging.info(f"Class list: {list(le.classes_)}")
    
    logging.info("Training model on entire training set...")
    
    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight='balanced_subsample',
        n_jobs=-1,
        random_state=RANDOM_STATE,
        max_features='log2',
        bootstrap=True,
        oob_score=True,
        max_samples=0.8
    )
    
    model.fit(X, y)
    logging.info("Model training completed")
    
    oob_score = model.oob_score_
    logging.info(f"Out-of-bag estimated accuracy: {oob_score:.4f}")
    
    train_pred = model.predict(X)
    train_accuracy = accuracy_score(y, train_pred)
    logging.info(f"Training set accuracy: {train_accuracy:.4f}")
    
    train_results = []
    for i, (seq, true_label) in enumerate(zip(sequences, labels)):
        predicted_label = le.inverse_transform([train_pred[i]])[0]
        
        probas = model.predict_proba(X[i])[0]
        confidence = np.max(probas)
        
        train_results.append({
            'Sequence': seq,
            'True_Label': true_label,
            'Predicted_Label': predicted_label,
            'Confidence': confidence,
            'Is_Correct': true_label == predicted_label
        })
    
    confidences = [res['Confidence'] for res in train_results]
    avg_confidence = np.mean(confidences)
    min_confidence = np.min(confidences)
    logging.info(f"Average confidence: {avg_confidence:.4f}")
    logging.info(f"Minimum confidence: {min_confidence:.4f}")
    
    plt.figure(figsize=(10, 6))
    plt.hist(confidences, bins=20, alpha=0.7, color='blue')
    plt.axvline(avg_confidence, color='red', linestyle='dashed', linewidth=1)
    plt.title('Training Set Prediction Confidence Distribution')
    plt.xlabel('Confidence')
    plt.ylabel('Number of Samples')
    plt.grid(True)
    conf_plot_path = os.path.join(output_dir, "confidence_distribution.png")
    plt.savefig(conf_plot_path)
    plt.close()
    logging.info(f"Confidence distribution plot saved to: {conf_plot_path}")
    
    def analyze_errors(results):
        errors = [res for res in results if not res['Is_Correct']]
        if not errors:
            logging.info("No classification errors, perfect model!")
            return
        
        error_df = pd.DataFrame(errors)
        
        plt.figure(figsize=(12, 8))
        sns.countplot(data=error_df, x='True_Label', hue='Predicted_Label')
        plt.title('Error Classification Distribution')
        plt.xticks(rotation=45)
        plt.tight_layout()
        error_plot_path = os.path.join(output_dir, "error_analysis.png")
        plt.savefig(error_plot_path)
        plt.close()
        logging.info(f"Error analysis plot saved to: {error_plot_path}")
        
        error_output_path = os.path.join(output_dir, "training_errors.xlsx")
        error_df.to_excel(error_output_path, index=False)
        logging.info(f"Error samples saved to: {error_output_path}")
        
        error_report = {
            "total_errors": len(errors),
            "error_rate": len(errors) / len(results),
            "most_common_errors": error_df.groupby(['True_Label', 'Predicted_Label']).size().to_dict(),
            "lowest_confidence_errors": error_df.nsmallest(5, 'Confidence').to_dict(orient='records')
        }
        
        report_path = os.path.join(output_dir, "error_report.json")
        with open(report_path, 'w') as f:
            json.dump(error_report, f, indent=2)
        logging.info(f"Error report saved to: {report_path}")
    
    analyze_errors(train_results)
    
    return model, le, k_size, train_results

def save_model(model, label_encoder, k_size, output_dir="saved_models"):
    os.makedirs(output_dir, exist_ok=True)
    
    model_path = os.path.join(output_dir, "virus_classifier.joblib")
    joblib.dump(model, model_path)
    
    encoder_path = os.path.join(output_dir, "label_encoder.joblib")
    joblib.dump(label_encoder, encoder_path)
    
    metadata = {
        'k_size': k_size,
        'classes': label_encoder.classes_.tolist(),
        'feature_size': FEATURE_SIZE
    }
    metadata_path = os.path.join(output_dir, "model_metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logging.info(f"Model saved to: {model_path}")
    logging.info(f"Label encoder saved to: {encoder_path}")
    logging.info(f"Metadata saved to: {metadata_path}")
    
    return model_path

def ensure_excel_path(path):
    if os.path.isdir(path):
        return os.path.join(path, "results.xlsx")
    
    if not path.lower().endswith('.xlsx'):
        return path + '.xlsx'
    
    return path

def predict_new_sequences(model, label_encoder, k_size, sequences, output_path=None):
    cleaned_sequences = [clean_sequence(seq) for seq in sequences]
    
    valid_sequences = [seq for seq in cleaned_sequences if len(seq) >= k_size]
    if len(valid_sequences) < len(sequences):
        logging.warning(f"Removed {len(sequences)-len(valid_sequences)} too short sequences")
    
    X = kmer_featurization(valid_sequences, k_size, FEATURE_SIZE)
    
    y_pred_encoded = model.predict(X)
    y_pred = label_encoder.inverse_transform(y_pred_encoded)
    
    probas = model.predict_proba(X)
    max_probas = np.max(probas, axis=1)
    
    results = []
    for i, seq in enumerate(valid_sequences):
        results.append({
            'Sequence': seq,
            'Predicted_Label': y_pred[i],
            'Confidence': max_probas[i]
        })
    
    if output_path:
        output_path = ensure_excel_path(output_path)
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        results_df = pd.DataFrame(results)
        results_df.to_excel(output_path, index=False)
        logging.info(f"Prediction results saved to: {output_path}")
    
    return results

def predict_test_set(model, label_encoder, k_size, test_sequences, test_labels, output_path):
    try:
        output_path = ensure_excel_path(output_path)
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        X_test = kmer_featurization(test_sequences, k_size, FEATURE_SIZE)
        
        y_pred_encoded = model.predict(X_test)
        y_pred = label_encoder.inverse_transform(y_pred_encoded)
        
        probas = model.predict_proba(X_test)
        max_probas = np.max(probas, axis=1)
        
        results = []
        for i, seq in enumerate(test_sequences):
            true_label = test_labels[i] if test_labels else None
            results.append({
                'Sequence': seq,
                'True_Label': true_label,
                'Predicted_Label': y_pred[i],
                'Confidence': max_probas[i],
                'Is_Correct': true_label == y_pred[i] if true_label is not None else None
            })
        
        results_df = pd.DataFrame(results)
        results_df.to_excel(output_path, index=False)
        logging.info(f"Test set prediction results saved to: {output_path}")
        
        if test_labels:
            known_labels = set(label_encoder.classes_)
            valid_indices = [i for i, label in enumerate(test_labels) if label in known_labels]
            
            if valid_indices:
                valid_test_labels = [test_labels[i] for i in valid_indices]
                valid_y_pred = [y_pred[i] for i in valid_indices]
                
                accuracy = accuracy_score(valid_test_labels, valid_y_pred)
                logging.info(f"Test set accuracy (known labels): {accuracy:.4f}")
                
                report_dir = os.path.dirname(output_path)
                report_path = os.path.join(report_dir, "classification_report.xlsx")
                
                report = classification_report(
                    valid_test_labels, valid_y_pred, 
                    output_dict=True
                )
                report_df = pd.DataFrame(report).transpose()
                report_df.to_excel(report_path)
                logging.info(f"Classification report saved to: {report_path}")
                
                return results, accuracy
            else:
                logging.warning("No known labels in test set, cannot calculate accuracy")
                return results, None
        else:
            logging.info("No true labels provided for test set, cannot calculate accuracy")
            return results, None
        
    except Exception as e:
        logging.error(f"Test set prediction failed: {str(e)}")
        raise

def main():
    print("=" * 50)
    print("Virus Typing Random Forest Classifier (Optimized Version)")
    print("=" * 50)
    
    output_dir = input("Please enter the output directory path: ").strip()
    if not output_dir:
        output_dir = "output_results"
    os.makedirs(output_dir, exist_ok=True)
    print(f"All results will be saved to: {output_dir}")
    
    model = None
    label_encoder = None
    k_size = 11
    
    train_option = input("\nTrain a new model? (y/n, default y): ").strip().lower() or 'y'
    
    if train_option == 'y':
        data_file = input("Training data Excel file path: ").strip()
        sequence_col = input("Sequence column name: ").strip()
        label_col = input("Label column name: ").strip()
        
        try:
            sequences, labels = load_data(data_file, sequence_col, label_col)
        except Exception as e:
            print(f"Error: {str(e)}")
            return
        
        try:
            model, label_encoder, k_size, train_results = train_random_forest_classifier(
                sequences, labels, output_dir=output_dir
            )
            
            train_output_path = os.path.join(output_dir, "training_set_predictions.xlsx")
            train_results_df = pd.DataFrame(train_results)
            train_results_df.to_excel(train_output_path, index=False)
            print(f"\nTraining set prediction results saved to: {train_output_path}")
            
            model_dir = os.path.join(output_dir, "saved_models")
            model_path = save_model(model, label_encoder, k_size, model_dir)
            print(f"Model saved to: {model_path}")
            
            metadata = {
                'k_size': k_size,
                'classes': label_encoder.classes_.tolist(),
                'feature_size': FEATURE_SIZE
            }
            metadata_path = os.path.join(output_dir, "model_metadata.json")
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            print(f"Model metadata saved to: {metadata_path}")
            
        except Exception as e:
            print(f"Model training failed: {str(e)}")
            logging.error(f"Model training failed: {str(e)}", exc_info=True)
            return
    else:
        model_dir = input("Model directory path: ").strip()
        model_path = os.path.join(model_dir, "virus_classifier.joblib")
        encoder_path = os.path.join(model_dir, "label_encoder.joblib")
        metadata_path = os.path.join(model_dir, "model_metadata.json")
        
        try:
            model = joblib.load(model_path)
            label_encoder = joblib.load(encoder_path)
            
            with open(metadata_path) as f:
                metadata = json.load(f)
                k_size = 11
            
            print(f"Successfully loaded model: {model_path}")
            print(f"k-mer size: {k_size}")
            print(f"Number of classes: {len(label_encoder.classes_)}")
            
        except Exception as e:
            print(f"Model loading failed: {str(e)}")
            return
    
    while True:
        print("\nPlease select prediction mode:")
        print("1. Predict new sequences")
        print("2. Predict test set")
        print("3. Exit")
        choice = input("Please enter option (1-3): ").strip()
        
        if choice == "1":
            new_seqs = []
            print("\nPlease enter sequences to predict (enter empty line to finish):")
            while True:
                seq = input("Sequence: ").strip()
                if not seq:
                    break
                new_seqs.append(seq)
            
            if new_seqs:
                output_path = input("Prediction results save path (press enter to use default path): ").strip()
                if not output_path:
                    output_path = os.path.join(output_dir, "new_predictions.xlsx")
                
                predictions = predict_new_sequences(model, label_encoder, k_size, new_seqs, output_path)
                print("\nPrediction results:")
                for i, pred in enumerate(predictions):
                    print(f"Sequence {i+1}:")
                    print(f"  Predicted label: {pred['Predicted_Label']}")
                    print(f"  Confidence: {pred['Confidence']:.4f}")
                    print(f"  Sequence fragment: {pred['Sequence'][:50]}...")
            else:
                print("No sequences entered!")
        
        elif choice == "2":
            test_file = input("\nTest set Excel file path: ").strip()
            test_seq_col = input("Test set sequence column name: ").strip()
            test_label_col = input("Test set label column name (press enter to skip): ").strip() or None
            
            try:
                test_sequences, test_labels = load_data(
                    test_file, test_seq_col, test_label_col, min_k=k_size
                )
            except Exception as e:
                print(f"Test set loading failed: {str(e)}")
                continue
            
            output_path = input("Test set prediction results save path (press enter to use default path): ").strip()
            if not output_path:
                output_path = os.path.join(output_dir, "test_set_predictions.xlsx")
            
            try:
                results, accuracy = predict_test_set(
                    model, label_encoder, k_size, test_sequences, test_labels, output_path
                )
                
                if accuracy is not None:
                    print(f"\nTest set prediction completed! Accuracy: {accuracy:.2%}")
                else:
                    print("\nTest set prediction completed!")
                
                print(f"Results saved to: {output_path}")
            except Exception as e:
                print(f"Test set prediction failed: {str(e)}")
        
        elif choice == "3":
            print("Program ended")
            break
        
        else:
            print("Invalid option, please re-enter")

if __name__ == "__main__":
    sys.setrecursionlimit(10000)
    main()
