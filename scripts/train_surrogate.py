"""
Train and evaluate ML surrogate models.

This script:
1. Generates training data using the simulator
2. Trains multiple ML models
3. Evaluates and compares them
4. Visualizes results
"""

import sys
import os
import time as timer  # Rename to avoid conflicts

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(project_root, 'src'))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from reservoirsim_ai.ml import (
    generate_training_data,
    split_dataset,
    compare_surrogates,
    SurrogateBuilder,
)
from reservoirsim_ai.simulation.simulation import SimulationConfig


def main():
    print("=" * 70)
    print("ML SURROGATE TRAINING")
    print("=" * 70)
    
    # ============================================================
    # 1. Define reservoir and simulation settings
    # ============================================================
    base_config = {
        "reservoir": {
            "length": 1000.0,
            "nx": 20,
            "porosity": 0.20,
            "permeability": 1.0e-13,
            "thickness": 10.0,
            "width": 100.0,
        },
        "fluid": {
            "viscosity": 0.001,
            "compressibility": 1.0e-9,
            "formation_volume_factor": 1.0,
        },
        "rock": {
            "compressibility": 1.0e-10,
        },
        "initial": {
            "pressure": 20.0e6,
        }
    }
    
    sim_config = SimulationConfig(
        total_time=100 * 86400,
        time_step=86400,
        well_index=0,
        well_type='bhp',
        bhp=18.0e6,
        output_interval=1,
    )
    
    # Parameters to vary
    parameter_names = ['permeability', 'porosity']
    parameter_ranges = {
        'permeability': (1.0e-15, 1.0e-12),  # 1 mD to 1000 mD
        'porosity': (0.05, 0.35),
    }
    
    output_columns = [
        'final_pressure',
        'cumulative_production',
        'avg_rate',
    ]
    
    # ============================================================
    # 2. Generate training data
    # ============================================================
    print(f"\n📊 Generating training data...")
    print(f"   Samples: 500")
    print(f"   Parameters: {parameter_names}")
    
    X, y, metadata = generate_training_data(
        base_config=base_config,
        sim_config=sim_config,
        parameter_names=parameter_names,
        parameter_ranges=parameter_ranges,
        n_samples=500,
        output_columns=output_columns,
        seed=42,
        verbose=True,
    )
    
    print(f"\n   X shape: {X.shape}")
    print(f"   y shape: {y.shape}")
    print(f"   Feature stats:")
    print(X.describe())
    
    # ============================================================
    # 3. Split data
    # ============================================================
    print(f"\n📊 Splitting dataset...")
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(
        X, y,
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
    )
    
    print(f"   Train: {len(X_train)} samples")
    print(f"   Validation: {len(X_val)} samples")
    print(f"   Test: {len(X_test)} samples")
    
    # ============================================================
    # 4. Train and compare models
    # ============================================================
    print(f"\n🚀 Training surrogate models...")
    
    start_time = timer.time()
    
    model_types = ['linear', 'ridge', 'random_forest', 'gradient_boosting']
    results = compare_surrogates(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        X_val=X_val,
        y_val=y_val,
        model_types=model_types,
        scale=True,
        verbose=True,
    )
    
    elapsed = timer.time() - start_time
    print(f"\n✅ All models trained in {elapsed:.2f} seconds!")
    
    # ============================================================
    # 5. Display results
    # ============================================================
    print(f"\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)
    
    # Create comparison table
    comparison = []
    for model_type, result in results.items():
        row = {
            'Model': model_type,
            'Train Time (s)': result.train_time,
            'Predict Time (s)': result.predict_time,
            'Test R²': result.metrics_test['avg_r2'],
            'Test RMSE': result.metrics_test['avg_rmse'],
            'Test MAE': result.metrics_test['avg_mae'],
        }
        comparison.append(row)
    
    df_comparison = pd.DataFrame(comparison)
    df_comparison = df_comparison.sort_values('Test R²', ascending=False)
    print(df_comparison.to_string(index=False))
    
    # Best model
    best_model = df_comparison.iloc[0]['Model']
    print(f"\n🏆 Best model: {best_model}")
    print(f"   Test R²: {df_comparison.iloc[0]['Test R²']:.4f}")
    
    # ============================================================
    # 6. Visualize results
    # ============================================================
    print(f"\n📈 Generating plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle('ML Surrogate Model Comparison', fontsize=16, fontweight='bold')
    
    # Plot 1: R² comparison
    ax1 = axes[0, 0]
    models = df_comparison['Model'].values
    r2_scores = df_comparison['Test R²'].values
    colors = ['green' if r2 > 0.9 else 'orange' if r2 > 0.7 else 'red' for r2 in r2_scores]
    ax1.bar(models, r2_scores, color=colors)
    ax1.axhline(y=0.9, color='green', linestyle='--', alpha=0.5, label='Excellent (0.9)')
    ax1.axhline(y=0.7, color='orange', linestyle='--', alpha=0.5, label='Good (0.7)')
    ax1.set_xlabel('Model')
    ax1.set_ylabel('R² Score')
    ax1.set_title('Test R² Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1.05)
    
    # Plot 2: Training time
    ax2 = axes[0, 1]
    ax2.bar(models, df_comparison['Train Time (s)'].values)
    ax2.set_xlabel('Model')
    ax2.set_ylabel('Training Time (seconds)')
    ax2.set_title('Training Time Comparison')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Actual vs Predicted (Best model)
    ax3 = axes[1, 0]
    best_result = results[best_model]
    X_test_scaled = best_result.scaler.transform(X_test) if best_result.scaler else X_test.values
    y_pred = best_result.model.predict(X_test_scaled)
    
    # Plot first output (final pressure)
    target_idx = 0
    target_name = y_test.columns[target_idx]
    y_true = y_test.iloc[:, target_idx].values
    y_pred_i = y_pred[:, target_idx] if y_pred.ndim > 1 else y_pred
    
    ax3.scatter(y_true, y_pred_i, alpha=0.5)
    ax3.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', label='Perfect Prediction')
    ax3.set_xlabel(f'True {target_name}')
    ax3.set_ylabel(f'Predicted {target_name}')
    ax3.set_title(f'Actual vs Predicted: {best_model} ({target_name})')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    r2 = r2_score(y_true, y_pred_i)
    ax3.text(0.05, 0.95, f'R² = {r2:.4f}', transform=ax3.transAxes, fontsize=12, verticalalignment='top')
    
    # Plot 4: Feature importance (if available)
    ax4 = axes[1, 1]
    if best_result.feature_importance is not None:
        imp_df = best_result.feature_importance
        ax4.barh(imp_df['feature'], imp_df['importance'])
        ax4.set_xlabel('Importance')
        ax4.set_title(f'Feature Importance: {best_model}')
        ax4.grid(True, alpha=0.3)
    else:
        ax4.text(0.5, 0.5, 'Feature importance not available\nfor this model type', 
                ha='center', va='center', transform=ax4.transAxes)
        ax4.set_title('Feature Importance')
    
    plt.tight_layout()
    plt.savefig('surrogate_results.png', dpi=150, bbox_inches='tight')
    print(f"   ✅ Plot saved: surrogate_results.png")
    plt.show()
    
    # ============================================================
    # 7. Save best model
    # ============================================================
    print(f"\n💾 Saving best model...")
    
    # Re-train best model on full training data
    best_builder = SurrogateBuilder(model_type=best_model, random_state=42)
    best_builder.fit(
        pd.concat([X_train, X_val], axis=0),
        pd.concat([y_train, y_val], axis=0),
        scale=True,
    )
    best_builder.save('best_surrogate_model.pkl')
    print(f"   ✅ Model saved: best_surrogate_model.pkl")
    
    # ============================================================
    # 8. Speed comparison
    # ============================================================
    print(f"\n⏱️ Speed Comparison:")
    
    # Time for one simulation
    from reservoirsim_ai.grid.reservoir import Reservoir
    from reservoirsim_ai.simulation.simulation import run_simulation
    
    # Generate a test sample
    test_params = {
        'permeability': 1.0e-13,
        'porosity': 0.20,
    }
    
    config = base_config.copy()
    config['reservoir']['permeability'] = test_params['permeability']
    config['reservoir']['porosity'] = test_params['porosity']
    
    # Simulator time
    start = timer.time()
    reservoir = Reservoir.from_config(config)
    df = run_simulation(reservoir, sim_config)
    simulator_time = timer.time() - start
    
    # Surrogate time
    X_test_sample = pd.DataFrame([test_params])
    start = timer.time()
    y_pred_sample = best_builder.predict(X_test_sample)
    surrogate_time = timer.time() - start
    
    print(f"   Full simulator: {simulator_time:.4f} seconds")
    print(f"   ML Surrogate: {surrogate_time:.4f} seconds")
    print(f"   Speed-up: {simulator_time / surrogate_time:.1f}x")
    
    print(f"\n✅ Surrogate training complete!")
    return results, best_builder


if __name__ == "__main__":
    main()