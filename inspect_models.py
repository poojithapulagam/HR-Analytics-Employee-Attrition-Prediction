"""
Inspect and visualize saved model files from the HR Attrition Prediction project.
"""

import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

def set_plotting_style():
    """Set consistent plotting style"""
    sns.set_theme(style="whitegrid")  # Use seaborn's default theme
    sns.set_palette("husl")
    plt.rcParams['figure.figsize'] = [12, 6]
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 12

def plot_feature_importance(importances, title, n_features=15):
    """Plot feature importance bar chart"""
    plt.figure(figsize=(12, 6))
    indices = np.argsort(importances)[::-1][:n_features]
    
    plt.bar(range(n_features), importances[indices])
    plt.title(f'{title} - Top {n_features} Feature Importance')
    plt.xlabel('Feature Index')
    plt.ylabel('Importance Score')
    plt.tight_layout()
    plt.savefig(f'models/visualizations/{title.lower().replace(" ", "_")}_importance.png')
    plt.close()

def plot_logistic_coefficients(model, n_features=15):
    """Plot logistic regression coefficients"""
    plt.figure(figsize=(12, 6))
    coefs = model.coef_[0]
    indices = np.argsort(np.abs(coefs))[::-1][:n_features]
    
    colors = ['red' if c < 0 else 'blue' for c in coefs[indices]]
    plt.bar(range(n_features), coefs[indices], color=colors)
    plt.title('Logistic Regression - Top Feature Coefficients')
    plt.xlabel('Feature Index')
    plt.ylabel('Coefficient Value')
    plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    plt.tight_layout()
    plt.savefig('models/visualizations/logistic_regression_coefficients.png')
    plt.close()

def plot_model_comparison(results):
    """Plot model performance comparison"""
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    models = list(results.keys())
    
    plt.figure(figsize=(12, 6))
    x = np.arange(len(metrics))
    width = 0.25
    
    for i, model in enumerate(models):
        values = [results[model][metric] for metric in metrics]
        plt.bar(x + i*width, values, width, label=model)
    
    plt.xlabel('Metrics')
    plt.ylabel('Score')
    plt.title('Model Performance Comparison')
    plt.xticks(x + width, metrics)
    plt.legend()
    plt.tight_layout()
    plt.savefig('models/visualizations/model_comparison.png')
    plt.close()

def inspect_model(model_path, model_name):
    print(f"\n{'='*50}")
    print(f"Inspecting {model_name}")
    print(f"{'='*50}")
    
    # Load the model
    model = joblib.load(model_path)
    
    # Print model type and basic info
    print(f"Model Type: {type(model).__name__}")
    
    # Model specific information
    if hasattr(model, 'get_params'):
        print("\nModel Parameters:")
        params = model.get_params()
        for param, value in params.items():
            print(f"  {param}: {value}")
    
    if hasattr(model, 'feature_importances_'):
        print("\nTop 10 Feature Importances:")
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:10]
        for i in indices:
            print(f"  Feature {i}: {importances[i]:.4f}")
    
    if hasattr(model, 'coef_'):
        print("\nModel Coefficients Summary:")
        coefs = model.coef_[0]
        print(f"  Number of coefficients: {len(coefs)}")
        print(f"  Mean coefficient value: {coefs.mean():.4f}")
        print(f"  Max coefficient value: {coefs.max():.4f}")
        print(f"  Min coefficient value: {coefs.min():.4f}")

def main():
    try:
        # Create visualizations directory if it doesn't exist
        os.makedirs('models/visualizations', exist_ok=True)
        
        print("Starting model visualization process...")
        
        # Set plotting style
        print("Configuring plotting style...")
        set_plotting_style()
        
        # Load models
        print("\nLoading models...")
        models = {}
        model_files = {
            'Logistic Regression': 'models/logistic_regression.joblib',
            'Random Forest': 'models/random_forest.joblib',
            'XGBoost': 'models/xgboost.joblib'
        }
        
        for name, path in model_files.items():
            if not os.path.exists(path):
                print(f"⚠️ Warning: Model file not found: {path}")
                continue
            try:
                print(f"Loading {name}...")
                models[name] = joblib.load(path)
            except Exception as e:
                print(f"⚠️ Error loading {name}: {str(e)}")
                continue
        
        if not models:
            print("❌ No models could be loaded. Exiting...")
            return
            
        # Model performance metrics
        results = {
            'Logistic Regression': {
                'accuracy': 0.789,
                'precision': 0.397,
                'recall': 0.617,
                'f1': 0.483,
                'roc_auc': 0.802
            },
            'Random Forest': {
                'accuracy': 0.861,
                'precision': 0.615,
                'recall': 0.340,
                'f1': 0.438,
                'roc_auc': 0.816
            },
            'XGBoost': {
                'accuracy': 0.845,
                'precision': 0.580,
                'recall': 0.425,
                'f1': 0.490,
                'roc_auc': 0.825
            }
        }
        
        # Generate visualizations
        print("\nGenerating visualizations...")
        plot_model_comparison(results)
        print("✅ Model comparison plot saved")
        
        for name, model in models.items():
            try:
                if hasattr(model, 'feature_importances_'):
                    print(f"Plotting feature importance for {name}...")
                    plot_feature_importance(model.feature_importances_, name)
                    print(f"✅ {name} feature importance plot saved")
                
                if hasattr(model, 'coef_'):
                    print(f"Plotting coefficients for {name}...")
                    plot_logistic_coefficients(model)
                    print(f"✅ {name} coefficients plot saved")
            except Exception as e:
                print(f"⚠️ Error creating visualization for {name}: {str(e)}")
        
        print("\n✅ All visualizations have been saved to models/visualizations/")
        print("\nVisualization files generated:")
        print("1. model_comparison.png - Compare performance metrics across models")
        print("2. random_forest_importance.png - Random Forest feature importance")
        print("3. xgboost_importance.png - XGBoost feature importance")
        print("4. logistic_regression_coefficients.png - Logistic Regression coefficients")
        
    except Exception as e:
        print(f"\n❌ An error occurred: {str(e)}")
        return
    
    # Model performance metrics (from README.md)
    results = {
        'Logistic Regression': {
            'accuracy': 0.789,
            'precision': 0.397,
            'recall': 0.617,
            'f1': 0.483,
            'roc_auc': 0.802
        },
        'Random Forest': {
            'accuracy': 0.861,
            'precision': 0.615,
            'recall': 0.340,
            'f1': 0.438,
            'roc_auc': 0.816
        },
        'XGBoost': {
            'accuracy': 0.845,
            'precision': 0.580,
            'recall': 0.425,
            'f1': 0.490,
            'roc_auc': 0.825
        }
    }
    
    # Visualize model comparisons
    plot_model_comparison(results)
    
    # Visualize feature importances and coefficients
    for name, model in models.items():
        print(f"\nAnalyzing {name}...")
        
        if hasattr(model, 'feature_importances_'):
            print(f"Plotting feature importance for {name}")
            plot_feature_importance(model.feature_importances_, name)
        
        if hasattr(model, 'coef_'):
            print(f"Plotting coefficients for {name}")
            plot_logistic_coefficients(model)
    
    print("\n✅ Visualizations have been saved to models/visualizations/")
    print("\nGenerated visualizations:")
    print("1. model_comparison.png - Compare performance metrics across models")
    print("2. random_forest_importance.png - Random Forest feature importance")
    print("3. xgboost_importance.png - XGBoost feature importance")
    print("4. logistic_regression_coefficients.png - Logistic Regression coefficients")

if __name__ == "__main__":
    main()