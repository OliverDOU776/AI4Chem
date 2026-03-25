#!/usr/bin/env python3
"""
Web UI Demo for PC-MG-MoE Polymer Pyrolysis Prediction
"""

import sys
import os
from pathlib import Path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from flask import Flask, render_template_string, request, jsonify
import pandas as pd
import numpy as np
import torch
import json
import io
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from itertools import product
import random

# Import the actual PC-MG-MoE model
from src.model.chem_moe import ChemMoE

app = Flask(__name__)

# Global variables
model = None
model_loaded = False
model_error = ""

ALLOW_MOCK_PREDICTIONS = os.getenv("AI4CHEM_ALLOW_MOCK", "").lower() in {
    "1", "true", "yes", "on"
}
MODEL_CANDIDATES = (
    Path(os.getenv("AI4CHEM_DEMO_CHECKPOINT", "models/joint/best_model.pt")),
    Path("models/joint/final_model.pt"),
    Path("models/joint/model.pt"),
)
CHECKPOINT_HINT = (
    "Demo checkpoints are not bundled with the public repo. Download the "
    "checkpoint package from the README link placeholder and extract it into "
    "models/ before starting the demo."
)

def load_model():
    """Load the trained PC-MG-MoE model."""
    global model, model_loaded, model_error
    model = None
    model_loaded = False
    model_error = ""
    
    try:
        model_path = next((path for path in MODEL_CANDIDATES if path.exists()), None)
        
        if model_path is not None:
            print(f"Loading PC-MG-MoE model from {model_path}")
            
            # Load checkpoint
            checkpoint = torch.load(model_path, map_location='cpu')
            
            # Get model configuration
            config = {
                'input_dim': 7,  # Fixed input dimension
                'encoder_dim': 512,  # Default hidden dimension
                'n_experts': 4,  # Fixed number of experts
                'use_masked_encoder': True,
                'n_layers': 10,  # Default number of layers
                'expert_out_dims': [3, 3, 3, 3]  # Each expert predicts 3 outputs
            }
            
            # Update config with saved values if available
            if 'config' in checkpoint:
                config.update(checkpoint['config'])
            
            print(f"Model config: {config}")
            
            # Initialize model with configuration
            model = ChemMoE(**config)
            
            # Load state dict
            if 'model_state_dict' in checkpoint:
                # Load the state dict with strict=False to handle architecture differences
                model.load_state_dict(checkpoint['model_state_dict'], strict=False)
                print("Loaded full model state dict")
            else:
                # Try loading individual components
                encoder_path = Path("models/pretrain/pretrained_encoder.pt")
                if encoder_path.exists():
                    model.encoder.load_state_dict(torch.load(encoder_path, map_location='cpu'))
                    print("Loaded pretrained encoder")
                
                # Load experts
                experts_dir = Path("models/experts")
                for i in range(4):
                    expert_path = experts_dir / f"expert_{i+1}" / "best_expert.pt"
                    if expert_path.exists():
                        model.experts[i].load_state_dict(torch.load(expert_path, map_location='cpu'))
                        print(f"Loaded expert {i+1}")
                
                # Load gate
                gate_path = Path("models/gate/best_gate.pt")
                if gate_path.exists():
                    model.gate.load_state_dict(torch.load(gate_path, map_location='cpu'))
                    print("Loaded trained gate")
            
            model.eval()
            model_loaded = True
            print("✓ PC-MG-MoE model loaded successfully")
        else:
            model_error = CHECKPOINT_HINT
            print(f"⚠ {model_error}")
            if ALLOW_MOCK_PREDICTIONS:
                print("⚠ AI4CHEM_ALLOW_MOCK is enabled, so the demo will use mock predictions.")
    except Exception as e:
        model_error = f"Failed to load demo checkpoint: {e}"
        print(f"✗ {model_error}")
        if ALLOW_MOCK_PREDICTIONS:
            print("⚠ AI4CHEM_ALLOW_MOCK is enabled, so the demo will use mock predictions.")

def predict_with_model(compositions, temperature, catalyst):
    """Make predictions using the trained PC-MG-MoE model."""
    print(f"🔬 predict_with_model called:")
    print(f"   model is None: {model is None}")
    print(f"   model_loaded: {model_loaded}")
    
    if model is None or not model_loaded:
        if ALLOW_MOCK_PREDICTIONS:
            print("⚠ Using mock predictions because AI4CHEM_ALLOW_MOCK is enabled.")
            return mock_predict(compositions, temperature, catalyst)
        raise RuntimeError(model_error or CHECKPOINT_HINT)
    
    try:
        print(f"✅ Using REAL PC-MG-MoE model")
        
        # Prepare input data
        input_data = {
            'PE': [compositions[0]],
            'PP': [compositions[1]], 
            'PS': [compositions[2]],
            'PVC': [compositions[3]],
            'OTHER': [compositions[4]],
            'Reaction temperature (℃)': [temperature],
            'Catalyst': [catalyst]
        }
        
        df = pd.DataFrame(input_data)
        print(f"   Input DataFrame: {df.iloc[0].to_dict()}")
        
        # Make prediction using the model
        with torch.no_grad():
            predictions_df, metadata = model.predict(df)
        
        # Extract the first (and only) prediction
        pred_row = predictions_df.iloc[0]
        print(f"   Raw model output: {pred_row.to_dict()}")
        
        # Map to standard output format using real model outputs
        predictions = {
            'Gas': float(pred_row.get('Gas', 0.0)),
            'Liquid': float(pred_row.get('Liquid', 0.0)),
            'Solid': float(pred_row.get('Solid', 0.0))
        }
        
        # Add detailed product information for display
        detailed_products = {}
        if 'Gasoline range hydrocarbons (C5-C12)' in pred_row:
            detailed_products['Gasoline (C5-C12)'] = float(pred_row['Gasoline range hydrocarbons (C5-C12)'])
        if 'Diesel range hydrocarbons (C13-C20)' in pred_row:
            detailed_products['Diesel (C13-C20)'] = float(pred_row['Diesel range hydrocarbons (C13-C20)'])
        if 'Wax (>C21)' in pred_row:
            detailed_products['Wax (>C21)'] = float(pred_row['Wax (>C21)'])
        if 'Aromatics' in pred_row:
            detailed_products['Aromatics'] = float(pred_row['Aromatics'])
        if 'BTX' in pred_row:
            detailed_products['BTX'] = float(pred_row['BTX'])
        if 'Styrene' in pred_row:
            detailed_products['Styrene'] = float(pred_row['Styrene'])
        
        # Add detailed products to predictions
        predictions.update(detailed_products)
        
        # Get expert routing information
        expert_assignment = int(metadata['expert_assignments'][0])
        routing_weights = [float(w) for w in metadata['routing_weights'][0]]
        
        print(f"   Final predictions: {predictions}")
        print(f"   Expert: {expert_assignment}, Weights: {routing_weights}")
        
        return predictions, expert_assignment, routing_weights
        
    except Exception as e:
        print(f"❌ Error in model prediction: {e}")
        import traceback
        traceback.print_exc()
        if ALLOW_MOCK_PREDICTIONS:
            print("⚠ Falling back to mock predictions because AI4CHEM_ALLOW_MOCK is enabled.")
            return mock_predict(compositions, temperature, catalyst)
        raise

def mock_predict(compositions, temperature, catalyst):
    """Mock prediction function for fallback when model is not available."""
    print(f"⚠️  USING MOCK PREDICTIONS - Real model not available!")
    print(f"   Input: PE={compositions[0]}, PP={compositions[1]}, PS={compositions[2]}, T={temperature}°C")
    
    # Simple mock predictions based on input
    pe, pp, ps, pvc, other = compositions
    
    # Mock product yields (simplified chemistry rules)
    gas = 0.15 + 0.1 * (temperature - 450) / 100
    liquid = 0.6 - 0.2 * ps  # PS produces more aromatics
    solid = 0.25 + 0.1 * pvc  # PVC produces more char
    
    # Add some randomness but keep realistic
    np.random.seed(int(sum(compositions) * 1000 + temperature))  # Make it reproducible
    gas = max(0.05, min(0.4, gas + np.random.normal(0, 0.02)))
    liquid = max(0.3, min(0.8, liquid + np.random.normal(0, 0.05)))
    solid = max(0.1, min(0.5, solid + np.random.normal(0, 0.02)))
    
    # Normalize to sum <= 1
    total = gas + liquid + solid
    if total > 1.0:
        gas /= total
        liquid /= total
        solid /= total
    
    predictions = {
        'Gas': float(gas),  # Convert to Python float
        'Liquid': float(liquid),
        'Solid': float(solid)
    }
    
    # Mock expert routing (based on dominant polymer)
    expert_weights = [pe + pp, ps, pvc, other]
    expert_weights = np.array(expert_weights) / max(sum(expert_weights), 1e-6)
    expert_assignment = int(np.argmax(expert_weights))  # Convert to Python int
    
    return predictions, expert_assignment, [float(w) for w in expert_weights]  # Convert to Python floats

def optimize_parameters(target_product='Liquid', n_samples=1000, temp_range=None, catalyst_options=None, composition_constraints=None):
    """
    Find optimal parameter combinations for maximum yield of target product.
    
    Args:
        target_product: Target product to maximize ('Gas', 'Liquid', 'Solid')
        n_samples: Number of Monte Carlo samples
        temp_range: Tuple (min_temp, max_temp) for temperature range
        catalyst_options: List of catalyst options (e.g., [0, 1] for no/yes)
        composition_constraints: Dict with constraints for polymer compositions
    """
    results = []
    
    # Default parameter ranges (can be overridden by lab-specific settings)
    if temp_range is None:
        temp_range = (350, 550)  # Default temperature range
    if catalyst_options is None:
        catalyst_options = [0, 1]  # Default: no catalyst / with catalyst
    if composition_constraints is None:
        composition_constraints = {
            'PE': (0.0, 1.0),
            'PP': (0.0, 1.0), 
            'PS': (0.0, 1.0),
            'PVC': (0.0, 1.0),
            'OTHER': (0.0, 1.0)
        }
    
    # Generate temperature samples
    temp_samples = np.linspace(temp_range[0], temp_range[1], max(20, int(np.sqrt(n_samples))))
    
    print(f"🔬 Lab Configuration:")
    print(f"   Temperature range: {temp_range[0]}-{temp_range[1]}°C")
    print(f"   Catalyst options: {catalyst_options}")
    print(f"   Composition constraints: {composition_constraints}")
    print(f"   Samples: {n_samples}")
    print(f"   Target: {target_product}")
    
    # Generate diverse polymer compositions within constraints
    for i in range(n_samples):
        # Generate constrained polymer compositions
        compositions = []
        for polymer in ['PE', 'PP', 'PS', 'PVC', 'OTHER']:
            min_val, max_val = composition_constraints.get(polymer, (0.0, 1.0))
            comp = np.random.uniform(min_val, max_val)
            compositions.append(comp)
        
        # Normalize to sum to 1.0 while respecting constraints
        compositions = np.array(compositions)
        total = compositions.sum()
        if total > 0:
            compositions = compositions / total
        else:
            # If all zeros, use uniform distribution
            compositions = np.random.dirichlet([1, 1, 1, 1, 1])
        
        # Sample temperature and catalyst within lab constraints
        temperature = np.random.choice(temp_samples)
        catalyst = np.random.choice(catalyst_options)
        
        try:
            predictions, expert_assignment, routing_weights = predict_with_model(
                compositions.tolist(), float(temperature), int(catalyst)
            )
            
            total_yield = sum(predictions.values())
            
            # Store results
            result = {
                'PE': float(compositions[0]),
                'PP': float(compositions[1]),
                'PS': float(compositions[2]),
                'PVC': float(compositions[3]),
                'OTHER': float(compositions[4]),
                'temperature': float(temperature),
                'catalyst': int(catalyst),
                'predictions': predictions,
                'total_yield': float(total_yield),
                'target_yield': float(predictions.get(target_product, 0)),
                'expert_assignment': expert_assignment,
                'routing_weights': routing_weights
            }
            results.append(result)
            
        except Exception as e:
            print(f"Error in optimization: {e}")
            continue
    
    # Sort by target product yield
    results.sort(key=lambda x: x['target_yield'], reverse=True)
    
    return results[:5]  # Return top 5

# HTML Template for main page
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>PC-MG-MoE Polymer Pyrolysis Predictor</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <style>
        .gradient-bg { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); }
        .polymer-card { transition: all 0.3s ease; }
        .polymer-card:hover { transform: translateY(-2px); }
    </style>
</head>
<body class="bg-gray-50 min-h-screen">
    <!-- Header -->
    <div class="gradient-bg text-white py-8">
        <div class="container mx-auto px-4">
            <h1 class="text-4xl font-bold text-center mb-2">PC-MG-MoE Polymer Pyrolysis Predictor</h1>
            <p class="text-center text-lg opacity-90">AI-Powered Mixture of Experts for Chemical Process Optimization</p>
            <div class="text-center mt-4 space-x-4">
                <span class="inline-block px-3 py-1 bg-white bg-opacity-20 rounded-full text-sm">
                    {{ "✓ Model Ready" if model_loaded else "⚠ Checkpoints Missing" }}
                </span>
                <a href="/optimize" class="inline-block px-4 py-2 bg-yellow-500 text-white rounded-full text-sm hover:bg-yellow-600 transition">
                    🔍 Parameter Optimizer
                </a>
            </div>
        </div>
    </div>

    <!-- Main Content -->
    <div class="container mx-auto px-4 py-8">
        <div class="grid grid-cols-1 lg:grid-cols-2 gap-8">
            
            <!-- Input Panel -->
            <div class="bg-white rounded-lg shadow-lg p-6">
                <h2 class="text-2xl font-bold mb-6 text-gray-800">Input Parameters</h2>
                
                <!-- Polymer Composition -->
                <div class="mb-6">
                    <h3 class="text-lg font-semibold mb-4 text-gray-700">Polymer Composition (mass fraction)</h3>
                    <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
                        <div class="polymer-card bg-gray-50 p-4 rounded-lg border">
                            <label class="block font-semibold text-gray-700 mb-2">Polyethylene (PE)</label>
                            <input type="number" id="PE" class="w-full px-3 py-2 border rounded-lg" 
                                   min="0" max="1" step="0.01" value="0.4" placeholder="0.00">
                        </div>
                        <div class="polymer-card bg-gray-50 p-4 rounded-lg border">
                            <label class="block font-semibold text-gray-700 mb-2">Polypropylene (PP)</label>
                            <input type="number" id="PP" class="w-full px-3 py-2 border rounded-lg" 
                                   min="0" max="1" step="0.01" value="0.3" placeholder="0.00">
                        </div>
                        <div class="polymer-card bg-gray-50 p-4 rounded-lg border">
                            <label class="block font-semibold text-gray-700 mb-2">Polystyrene (PS)</label>
                            <input type="number" id="PS" class="w-full px-3 py-2 border rounded-lg" 
                                   min="0" max="1" step="0.01" value="0.2" placeholder="0.00">
                        </div>
                        <div class="polymer-card bg-gray-50 p-4 rounded-lg border">
                            <label class="block font-semibold text-gray-700 mb-2">Polyvinyl Chloride (PVC)</label>
                            <input type="number" id="PVC" class="w-full px-3 py-2 border rounded-lg" 
                                   min="0" max="1" step="0.01" value="0.1" placeholder="0.00">
                        </div>
                        <div class="polymer-card bg-gray-50 p-4 rounded-lg border">
                            <label class="block font-semibold text-gray-700 mb-2">Other Polymers</label>
                            <input type="number" id="OTHER" class="w-full px-3 py-2 border rounded-lg" 
                                   min="0" max="1" step="0.01" value="0.0" placeholder="0.00">
                        </div>
                    </div>
                    <div class="mt-4 p-3 bg-blue-50 rounded-lg">
                        <p class="text-sm text-blue-700">
                            <span class="font-semibold">Note:</span> Compositions must sum to 1.0. 
                            <span id="composition-sum" class="font-mono bg-blue-100 px-2 py-1 rounded">1.00</span>
                        </p>
                    </div>
                </div>

                <!-- Process Conditions -->
                <div class="mb-6">
                    <h3 class="text-lg font-semibold mb-4 text-gray-700">Process Conditions</h3>
                    <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
                        <div>
                            <label class="block font-semibold text-gray-700 mb-2">Temperature (°C)</label>
                            <input type="number" id="temperature" class="w-full px-3 py-2 border rounded-lg" 
                                   min="300" max="600" value="450" placeholder="450">
                            <p class="text-xs text-gray-500 mt-1">Typical range: 300-600°C</p>
                        </div>
                        <div>
                            <label class="block font-semibold text-gray-700 mb-2">Catalyst</label>
                            <select id="catalyst" class="w-full px-3 py-2 border rounded-lg">
                                <option value="0">No Catalyst</option>
                                <option value="1">With Catalyst</option>
                            </select>
                        </div>
                    </div>
                </div>

                <!-- Action Buttons -->
                <div class="flex flex-col sm:flex-row gap-4">
                    <button id="predict-btn" class="flex-1 bg-blue-600 text-white py-3 px-6 rounded-lg font-semibold hover:bg-blue-700 transition duration-300">
                        🔮 Predict Yields
                    </button>
                    <button id="preset-btn" class="flex-1 bg-green-600 text-white py-3 px-6 rounded-lg font-semibold hover:bg-green-700 transition duration-300">
                        📋 Load Preset
                    </button>
                </div>
            </div>

            <!-- Results Panel -->
            <div class="bg-white rounded-lg shadow-lg p-6">
                <h2 class="text-2xl font-bold mb-6 text-gray-800">Prediction Results</h2>
                
                <div id="results-container" class="text-center text-gray-500 py-12">
                    <div class="text-6xl mb-4">🧪</div>
                    <p class="text-lg">Enter polymer composition and click "Predict Yields" to see results</p>
                </div>
            </div>
        </div>

        <!-- Visualization Section -->
        <div id="visualization-section" class="mt-8 bg-white rounded-lg shadow-lg p-6" style="display: none;">
            <h2 class="text-2xl font-bold mb-6 text-gray-800">Analysis & Visualization</h2>
            <div id="visualization-container"></div>
        </div>
    </div>

    <!-- Footer -->
    <footer class="bg-gray-800 text-white py-8 mt-12">
        <div class="container mx-auto px-4 text-center">
            <p class="text-lg font-semibold mb-2">PC-MG-MoE: Polymer Constrained Multi-Gate Mixture of Experts</p>
            <p class="text-gray-400">Advanced AI for Chemical Process Optimization | Research Demo</p>
            <div class="mt-4 text-sm text-gray-500">
                <p>⚠ This is a research prototype. Validate results experimentally before industrial application.</p>
            </div>
        </div>
    </footer>

    <script>
        document.addEventListener('DOMContentLoaded', function() {
            const polymers = ['PE', 'PP', 'PS', 'PVC', 'OTHER'];
            const compositionInputs = polymers.map(p => document.getElementById(p));
            const compositionSum = document.getElementById('composition-sum');
            const predictBtn = document.getElementById('predict-btn');
            const presetBtn = document.getElementById('preset-btn');
            const resultsContainer = document.getElementById('results-container');
            const visualizationSection = document.getElementById('visualization-section');

            // Update composition sum
            function updateCompositionSum() {
                const sum = compositionInputs.reduce((total, input) => total + parseFloat(input.value || 0), 0);
                compositionSum.textContent = sum.toFixed(3);
                compositionSum.className = Math.abs(sum - 1.0) < 0.01 ? 
                    'font-mono bg-green-100 px-2 py-1 rounded text-green-800' : 
                    'font-mono bg-red-100 px-2 py-1 rounded text-red-800';
            }

            compositionInputs.forEach(input => {
                input.addEventListener('input', updateCompositionSum);
            });

            // Load preset
            presetBtn.addEventListener('click', function() {
                const presets = [
                    { PE: 0.5, PP: 0.3, PS: 0.2, PVC: 0.0, OTHER: 0.0 },
                    { PE: 0.0, PP: 0.0, PS: 1.0, PVC: 0.0, OTHER: 0.0 },
                    { PE: 0.0, PP: 0.0, PS: 0.0, PVC: 1.0, OTHER: 0.0 },
                    { PE: 0.3, PP: 0.3, PS: 0.0, PVC: 0.0, OTHER: 0.4 }
                ];
                
                const preset = presets[Math.floor(Math.random() * presets.length)];
                Object.entries(preset).forEach(([polymer, value]) => {
                    document.getElementById(polymer).value = value;
                });
                updateCompositionSum();
            });

            // Make prediction
            predictBtn.addEventListener('click', async function() {
                // Clear previous results immediately
                resultsContainer.innerHTML = `
                    <div class="text-center text-gray-500 py-12">
                        <div class="text-6xl mb-4">🔄</div>
                        <p class="text-lg">Processing prediction...</p>
                    </div>
                `;
                visualizationSection.style.display = 'none';
                
                predictBtn.disabled = true;
                predictBtn.innerHTML = '🔄 Predicting...';

                try {
                    const data = {};
                    polymers.forEach(p => {
                        data[p] = parseFloat(document.getElementById(p).value || 0);
                    });
                    data.temperature = parseFloat(document.getElementById('temperature').value);
                    data.catalyst = parseFloat(document.getElementById('catalyst').value);
                    
                    // Add timestamp to prevent caching
                    data.timestamp = Date.now();
                    
                    console.log('Sending prediction request:', data);

                    const response = await fetch('/predict', {
                        method: 'POST',
                        headers: { 
                            'Content-Type': 'application/json',
                            'Cache-Control': 'no-cache'
                        },
                        body: JSON.stringify(data)
                    });

                    const result = await response.json();
                    console.log('Received prediction result:', result);

                    if (response.ok) {
                        displayResults(result);
                        generateVisualization(result);
                    } else {
                        resultsContainer.innerHTML = `
                            <div class="text-center text-red-500 py-12">
                                <div class="text-6xl mb-4">❌</div>
                                <p class="text-lg">Error: ${result.error}</p>
                            </div>
                        `;
                    }
                } catch (error) {
                    console.error('Prediction error:', error);
                    resultsContainer.innerHTML = `
                        <div class="text-center text-red-500 py-12">
                            <div class="text-6xl mb-4">❌</div>
                            <p class="text-lg">Prediction failed: ${error.message}</p>
                        </div>
                    `;
                } finally {
                    predictBtn.disabled = false;
                    predictBtn.innerHTML = '🔮 Predict Yields';
                }
            });

            function displayResults(result) {
                const { predictions, total_yield, expert_assignment, routing_weights, mass_balance_ok } = result;

                let html = `
                    <div class="text-left space-y-6">
                        <div>
                            <h3 class="text-xl font-bold text-gray-800 mb-4">🧪 Predicted Product Yields</h3>
                            <div class="space-y-3">
                `;

                Object.entries(predictions).forEach(([product, yield]) => {
                    html += `
                        <div class="bg-gray-50 p-4 rounded-lg flex justify-between items-center">
                            <div class="font-semibold text-gray-700">${product}</div>
                            <div class="text-2xl font-bold text-blue-600">${(yield * 100).toFixed(1)}%</div>
                        </div>
                    `;
                });

                html += `
                            </div>
                        </div>
                        <div class="bg-gray-50 p-4 rounded-lg">
                            <h4 class="font-bold text-gray-800 mb-2">📊 Summary</h4>
                            <div class="grid grid-cols-2 gap-4 text-sm">
                                <div>
                                    <span class="text-gray-600">Total Yield:</span>
                                    <span class="font-bold ${mass_balance_ok ? 'text-green-600' : 'text-red-600'}">${(total_yield * 100).toFixed(1)}%</span>
                                </div>
                                <div>
                                    <span class="text-gray-600">Expert Used:</span>
                                    <span class="font-bold text-blue-600">Expert ${expert_assignment + 1}</span>
                                </div>
                                <div>
                                    <span class="text-gray-600">Mass Balance:</span>
                                    <span class="font-bold ${mass_balance_ok ? 'text-green-600' : 'text-red-600'}">${mass_balance_ok ? '✓ OK' : '⚠ Check'}</span>
                                </div>
                                <div>
                                    <span class="text-gray-600">Confidence:</span>
                                    <span class="font-bold text-purple-600">${(Math.max(...routing_weights) * 100).toFixed(1)}%</span>
                                </div>
                            </div>
                        </div>
                    </div>
                `;

                resultsContainer.innerHTML = html;
            }

            async function generateVisualization(result) {
                try {
                    const response = await fetch('/visualize', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify(result)
                    });

                    const vizResult = await response.json();
                    
                    if (response.ok) {
                        document.getElementById('visualization-container').innerHTML = `
                            <img src="data:image/png;base64,${vizResult.plot}" class="w-full rounded-lg shadow-lg">
                        `;
                        visualizationSection.style.display = 'block';
                    }
                } catch (error) {
                    console.error('Visualization failed:', error);
                }
            }

            updateCompositionSum();
        });
    </script>
</body>
</html>
'''

# HTML Template for optimization page
OPTIMIZE_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Parameter Optimizer - PC-MG-MoE</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <style>
        .gradient-bg { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); }
    </style>
</head>
<body class="bg-gray-50 min-h-screen">
    <!-- Header -->
    <div class="gradient-bg text-white py-8">
        <div class="container mx-auto px-4">
            <h1 class="text-4xl font-bold text-center mb-2">Parameter Optimizer</h1>
            <p class="text-center text-lg opacity-90">Find Optimal Conditions for Maximum Product Yield</p>
            <div class="text-center mt-4">
                <a href="/" class="inline-block px-4 py-2 bg-white bg-opacity-20 rounded-full text-sm hover:bg-white hover:bg-opacity-30 transition">
                    ← Back to Predictor
                </a>
            </div>
        </div>
    </div>

    <!-- Main Content -->
    <div class="container mx-auto px-4 py-8">
        <!-- Lab Configuration Panel -->
        <div class="bg-white rounded-lg shadow-lg p-6 mb-8">
            <h2 class="text-2xl font-bold mb-6 text-gray-800">🔬 Lab Configuration</h2>
            <p class="text-gray-600 mb-6">Configure your laboratory's operating constraints and equipment capabilities</p>
            
            <!-- Temperature Range -->
            <div class="mb-6">
                <h3 class="text-lg font-semibold mb-4 text-gray-700">Temperature Range (°C)</h3>
                <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <div>
                        <label class="block font-medium text-gray-600 mb-2">Minimum Temperature</label>
                        <input type="number" id="temp-min" class="w-full px-3 py-2 border rounded-lg" 
                               value="350" min="250" max="800" step="10">
                        <p class="text-xs text-gray-500 mt-1">Your reactor's minimum operating temperature</p>
                    </div>
                    <div>
                        <label class="block font-medium text-gray-600 mb-2">Maximum Temperature</label>
                        <input type="number" id="temp-max" class="w-full px-3 py-2 border rounded-lg" 
                               value="550" min="250" max="800" step="10">
                        <p class="text-xs text-gray-500 mt-1">Your reactor's maximum safe temperature</p>
                    </div>
                </div>
            </div>

            <!-- Catalyst Options -->
            <div class="mb-6">
                <h3 class="text-lg font-semibold mb-4 text-gray-700">Available Catalyst Systems</h3>
                <div class="grid grid-cols-2 gap-4">
                    <label class="flex items-center p-3 border rounded-lg hover:bg-gray-50">
                        <input type="checkbox" id="catalyst-none" class="mr-3" checked>
                        <span class="font-medium">No Catalyst (Thermal only)</span>
                    </label>
                    <label class="flex items-center p-3 border rounded-lg hover:bg-gray-50">
                        <input type="checkbox" id="catalyst-available" class="mr-3" checked>
                        <span class="font-medium">Catalyst Available</span>
                    </label>
                </div>
                <p class="text-xs text-gray-500 mt-2">Select catalyst systems available in your lab</p>
            </div>

            <!-- Polymer Constraints (Optional) -->
            <div class="mb-6">
                <h3 class="text-lg font-semibold mb-4 text-gray-700">Polymer Composition Constraints (Optional)</h3>
                <div class="grid grid-cols-1 md:grid-cols-5 gap-4">
                    <div>
                        <label class="block font-medium text-gray-600 mb-2">PE Max %</label>
                        <input type="number" id="pe-max" class="w-full px-3 py-2 border rounded-lg" 
                               value="100" min="0" max="100" step="1">
                    </div>
                    <div>
                        <label class="block font-medium text-gray-600 mb-2">PP Max %</label>
                        <input type="number" id="pp-max" class="w-full px-3 py-2 border rounded-lg" 
                               value="100" min="0" max="100" step="1">
                    </div>
                    <div>
                        <label class="block font-medium text-gray-600 mb-2">PS Max %</label>
                        <input type="number" id="ps-max" class="w-full px-3 py-2 border rounded-lg" 
                               value="100" min="0" max="100" step="1">
                    </div>
                    <div>
                        <label class="block font-medium text-gray-600 mb-2">PVC Max %</label>
                        <input type="number" id="pvc-max" class="w-full px-3 py-2 border rounded-lg" 
                               value="100" min="0" max="100" step="1">
                    </div>
                    <div>
                        <label class="block font-medium text-gray-600 mb-2">Other Max %</label>
                        <input type="number" id="other-max" class="w-full px-3 py-2 border rounded-lg" 
                               value="100" min="0" max="100" step="1">
                    </div>
                </div>
                <p class="text-xs text-gray-500 mt-2">Set maximum allowable percentages based on your feedstock availability</p>
            </div>
        </div>

        <!-- Optimization Panel -->
        <div class="bg-white rounded-lg shadow-lg p-6 mb-8">
            <h2 class="text-2xl font-bold mb-6 text-gray-800">🎯 Optimization Parameters</h2>
            
            <div class="grid grid-cols-1 md:grid-cols-3 gap-6">
                <div>
                    <label class="block font-semibold text-gray-700 mb-2">Target Product</label>
                    <select id="target-product" class="w-full px-3 py-2 border rounded-lg">
                        <option value="Liquid">Liquid Products</option>
                        <option value="Gas">Gas Products</option>
                        <option value="Solid">Solid Products</option>
                    </select>
                </div>
                
                <div>
                    <label class="block font-semibold text-gray-700 mb-2">Number of Samples</label>
                    <select id="n-samples" class="w-full px-3 py-2 border rounded-lg">
                        <option value="500">500 (Fast)</option>
                        <option value="1000" selected>1000 (Balanced)</option>
                        <option value="2000">2000 (Thorough)</option>
                    </select>
                </div>
                
                <div class="flex items-end">
                    <button id="optimize-btn" class="w-full bg-purple-600 text-white py-3 px-6 rounded-lg font-semibold hover:bg-purple-700 transition duration-300">
                        🚀 Find Optimal Conditions
                    </button>
                </div>
            </div>
        </div>

        <!-- Results -->
        <div id="results-section" class="hidden">
            <div class="bg-white rounded-lg shadow-lg p-6">
                <h2 class="text-2xl font-bold mb-6 text-gray-800">Top 5 Optimal Conditions</h2>
                <div id="optimization-results"></div>
            </div>
        </div>

        <!-- Loading -->
        <div id="loading-section" class="hidden text-center py-12">
            <div class="text-6xl mb-4">⚙️</div>
            <p class="text-lg text-gray-600">Optimizing parameters...</p>
            <div class="mt-4">
                <div class="inline-block w-8 h-8 border-4 border-blue-200 border-t-blue-600 rounded-full animate-spin"></div>
            </div>
        </div>
    </div>

    <script>
        document.addEventListener('DOMContentLoaded', function() {
            const optimizeBtn = document.getElementById('optimize-btn');
            const targetProduct = document.getElementById('target-product');
            const nSamples = document.getElementById('n-samples');
            const resultsSection = document.getElementById('results-section');
            const loadingSection = document.getElementById('loading-section');
            const optimizationResults = document.getElementById('optimization-results');

            optimizeBtn.addEventListener('click', async function() {
                optimizeBtn.disabled = true;
                optimizeBtn.innerHTML = '⚙️ Optimizing...';
                resultsSection.classList.add('hidden');
                loadingSection.classList.remove('hidden');

                try {
                    // Collect lab configuration
                    const tempMin = parseInt(document.getElementById('temp-min').value);
                    const tempMax = parseInt(document.getElementById('temp-max').value);
                    const catalystNone = document.getElementById('catalyst-none').checked;
                    const catalystAvailable = document.getElementById('catalyst-available').checked;
                    
                    // Build catalyst options
                    const catalystOptions = [];
                    if (catalystNone) catalystOptions.push(0);
                    if (catalystAvailable) catalystOptions.push(1);
                    
                    // Collect composition constraints
                    const compositionConstraints = {
                        'PE': [0, parseFloat(document.getElementById('pe-max').value) / 100],
                        'PP': [0, parseFloat(document.getElementById('pp-max').value) / 100],
                        'PS': [0, parseFloat(document.getElementById('ps-max').value) / 100],
                        'PVC': [0, parseFloat(document.getElementById('pvc-max').value) / 100],
                        'OTHER': [0, parseFloat(document.getElementById('other-max').value) / 100]
                    };
                    
                    // Validate temperature range
                    if (tempMin >= tempMax) {
                        alert('Minimum temperature must be less than maximum temperature');
                        return;
                    }
                    
                    if (catalystOptions.length === 0) {
                        alert('Please select at least one catalyst option');
                        return;
                    }
                    
                    const response = await fetch('/api/optimize', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                            target_product: targetProduct.value,
                            n_samples: parseInt(nSamples.value),
                            temp_range: [tempMin, tempMax],
                            catalyst_options: catalystOptions,
                            composition_constraints: compositionConstraints
                        })
                    });

                    const result = await response.json();

                    if (response.ok) {
                        displayOptimizationResults(result.results, targetProduct.value);
                        resultsSection.classList.remove('hidden');
                    } else {
                        alert('Error: ' + result.error);
                    }
                } catch (error) {
                    alert('Optimization failed: ' + error.message);
                } finally {
                    optimizeBtn.disabled = false;
                    optimizeBtn.innerHTML = '🚀 Find Optimal Conditions';
                    loadingSection.classList.add('hidden');
                }
            });

            function displayOptimizationResults(results, targetProduct) {
                let html = `
                    <div class="space-y-6">
                        <div class="text-sm text-gray-600 mb-4">
                            Optimized for maximum <span class="font-semibold">${targetProduct}</span> yield
                        </div>
                `;

                results.forEach((result, index) => {
                    const rank = index + 1;
                    const targetYield = result.target_yield;
                    const totalYield = result.total_yield;

                    html += `
                        <div class="border rounded-lg p-6 ${rank === 1 ? 'border-gold bg-yellow-50' : 'border-gray-200'}">
                            <div class="flex justify-between items-start mb-4">
                                <h3 class="text-xl font-bold text-gray-800">
                                    🏆 Rank ${rank} 
                                    ${rank === 1 ? '<span class="text-yellow-600">(Best)</span>' : ''}
                                </h3>
                                <div class="text-right">
                                    <div class="text-2xl font-bold text-blue-600">${(targetYield * 100).toFixed(1)}%</div>
                                    <div class="text-sm text-gray-600">${targetProduct} Yield</div>
                                </div>
                            </div>

                            <div class="grid grid-cols-2 md:grid-cols-4 gap-4 mb-4">
                                <div class="bg-white p-3 rounded border">
                                    <div class="text-xs text-gray-500">Temperature</div>
                                    <div class="font-semibold">${result.temperature.toFixed(0)}°C</div>
                                </div>
                                <div class="bg-white p-3 rounded border">
                                    <div class="text-xs text-gray-500">Catalyst</div>
                                    <div class="font-semibold">${result.catalyst ? 'Yes' : 'No'}</div>
                                </div>
                                <div class="bg-white p-3 rounded border">
                                    <div class="text-xs text-gray-500">Expert</div>
                                    <div class="font-semibold">Expert ${result.expert_assignment + 1}</div>
                                </div>
                                <div class="bg-white p-3 rounded border">
                                    <div class="text-xs text-gray-500">Total Yield</div>
                                    <div class="font-semibold">${(totalYield * 100).toFixed(1)}%</div>
                                </div>
                            </div>

                            <div class="mb-4">
                                <h4 class="font-semibold text-gray-700 mb-2">Polymer Composition</h4>
                                <div class="grid grid-cols-5 gap-2">
                                    <div class="text-center p-2 bg-red-100 rounded">
                                        <div class="text-xs text-gray-600">PE</div>
                                        <div class="font-semibold">${(result.PE * 100).toFixed(1)}%</div>
                                    </div>
                                    <div class="text-center p-2 bg-blue-100 rounded">
                                        <div class="text-xs text-gray-600">PP</div>
                                        <div class="font-semibold">${(result.PP * 100).toFixed(1)}%</div>
                                    </div>
                                    <div class="text-center p-2 bg-green-100 rounded">
                                        <div class="text-xs text-gray-600">PS</div>
                                        <div class="font-semibold">${(result.PS * 100).toFixed(1)}%</div>
                                    </div>
                                    <div class="text-center p-2 bg-yellow-100 rounded">
                                        <div class="text-xs text-gray-600">PVC</div>
                                        <div class="font-semibold">${(result.PVC * 100).toFixed(1)}%</div>
                                    </div>
                                    <div class="text-center p-2 bg-purple-100 rounded">
                                        <div class="text-xs text-gray-600">OTHER</div>
                                        <div class="font-semibold">${(result.OTHER * 100).toFixed(1)}%</div>
                                    </div>
                                </div>
                            </div>

                            <div>
                                <h4 class="font-semibold text-gray-700 mb-2">Product Distribution</h4>
                                <div class="grid grid-cols-3 gap-2">
                    `;

                    Object.entries(result.predictions).forEach(([product, yield]) => {
                        const isTarget = product === targetProduct;
                        html += `
                            <div class="text-center p-2 rounded ${isTarget ? 'bg-blue-200 border-2 border-blue-500' : 'bg-gray-100'}">
                                <div class="text-xs text-gray-600">${product} ${isTarget ? '(Target)' : ''}</div>
                                <div class="font-semibold">${(yield * 100).toFixed(1)}%</div>
                            </div>
                        `;
                    });

                    html += `
                                </div>
                            </div>
                        </div>
                    `;
                });

                html += `</div>`;
                optimizationResults.innerHTML = html;
            }
        });
    </script>
</body>
</html>
'''

@app.route('/')
def index():
    """Main page."""
    return render_template_string(HTML_TEMPLATE, model_loaded=model_loaded)

@app.route('/optimize')
def optimize_page():
    """Optimization page."""
    return render_template_string(OPTIMIZE_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests."""
    try:
        data = request.json
        
        # Extract inputs
        polymers = ['PE', 'PP', 'PS', 'PVC', 'OTHER']
        compositions = [float(data.get(p, 0)) for p in polymers]
        temperature = float(data.get('temperature', 450))
        catalyst = float(data.get('catalyst', 0))
        
        # Debug: Print what we received
        print(f"🔍 PREDICTION REQUEST DEBUG:")
        print(f"   Compositions: {compositions}")
        print(f"   Temperature: {temperature}°C")
        print(f"   Catalyst: {catalyst}")
        print(f"   Model loaded: {model_loaded}")
        print(f"   Model object: {model is not None}")
        
        # Validate
        total_comp = sum(compositions)
        if abs(total_comp - 1.0) > 0.01:
            return jsonify({'error': f'Compositions must sum to 1.0 (current: {total_comp:.3f})'}), 400
        
        if not 300 <= temperature <= 600:
            return jsonify({'error': 'Temperature must be between 300-600°C'}), 400
        
        # Make prediction with detailed debugging
        print(f"🧠 Calling predict_with_model...")
        try:
            predictions, expert_assignment, routing_weights = predict_with_model(compositions, temperature, catalyst)
        except RuntimeError as e:
            return jsonify({'error': str(e)}), 503
        
        # Debug: Print what we got back
        print(f"   Predictions: {predictions}")
        print(f"   Expert: {expert_assignment}")
        print(f"   Routing weights: {routing_weights}")
        
        # Calculate totals
        total_yield = sum(predictions.values())
        
        response = {
            'predictions': predictions,
            'total_yield': total_yield,
            'expert_assignment': expert_assignment,
            'routing_weights': routing_weights,
            'mass_balance_ok': total_yield <= 1.0,
            'debug_info': {
                'model_loaded': model_loaded,
                'model_exists': model is not None,
                'input_hash': hash(str(compositions + [temperature, catalyst]))  # For tracking if inputs actually change
            }
        }
        
        print(f"📤 Sending response with total_yield: {total_yield:.4f}")
        return jsonify(response)
        
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/api/optimize', methods=['POST'])
def api_optimize():
    """Handle optimization requests with lab-specific configurations."""
    try:
        data = request.json
        target_product = data.get('target_product', 'Liquid')
        n_samples = data.get('n_samples', 1000)
        
        # Extract lab configuration (with defaults)
        temp_range = data.get('temp_range', (350, 550))
        catalyst_options = data.get('catalyst_options', [0, 1])
        composition_constraints = data.get('composition_constraints', None)
        
        # Convert composition constraints format if provided
        if composition_constraints:
            # Convert from {'PE': [0, 1.0], ...} to {'PE': (0.0, 1.0), ...}
            formatted_constraints = {}
            for polymer, (min_val, max_val) in composition_constraints.items():
                formatted_constraints[polymer] = (float(min_val), float(max_val))
            composition_constraints = formatted_constraints
        
        # Validate inputs
        if temp_range[0] >= temp_range[1]:
            return jsonify({'error': 'Minimum temperature must be less than maximum temperature'}), 400
        
        if not catalyst_options or len(catalyst_options) == 0:
            return jsonify({'error': 'At least one catalyst option must be selected'}), 400
        
        # Run optimization with lab configuration
        results = optimize_parameters(
            target_product=target_product, 
            n_samples=n_samples,
            temp_range=temp_range,
            catalyst_options=catalyst_options,
            composition_constraints=composition_constraints
        )
        
        return jsonify({
            'success': True,
            'results': results,
            'target_product': target_product,
            'n_samples': n_samples,
            'lab_config': {
                'temp_range': temp_range,
                'catalyst_options': catalyst_options,
                'composition_constraints': composition_constraints
            }
        })
        
    except Exception as e:
        print(f"Optimization error: {e}")  # Debug print
        return jsonify({'error': f'Optimization failed: {str(e)}'}), 500

@app.route('/visualize', methods=['POST'])
def visualize():
    """Generate visualization."""
    try:
        data = request.json
        predictions = data['predictions']
        routing_weights = data['routing_weights']
        
        # Create plots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle('PC-MG-MoE Prediction Analysis', fontsize=16, fontweight='bold')
        
        # 1. Product yields
        products = list(predictions.keys())
        yields = list(predictions.values())
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
        
        bars = ax1.bar(products, yields, color=colors)
        ax1.set_title('Predicted Product Yields')
        ax1.set_ylabel('Mass Fraction')
        ax1.grid(axis='y', alpha=0.3)
        
        for bar, value in zip(bars, yields):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # 2. Expert routing
        experts = [f'Expert {i+1}' for i in range(len(routing_weights))]
        expert_colors = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12']
        
        ax2.pie(routing_weights, labels=experts, autopct='%1.1f%%',
               colors=expert_colors[:len(routing_weights)], startangle=90)
        ax2.set_title('Expert Assignment')
        
        # 3. Mass balance
        total_yield = sum(yields)
        mass_data = [total_yield, max(0, 1.0 - total_yield)]
        mass_labels = ['Predicted Yield', 'Remaining']
        
        ax3.bar(mass_labels, mass_data, color=['#27AE60' if total_yield <= 1.0 else '#E74C3C', '#ECF0F1'])
        ax3.set_title('Mass Balance Check')
        ax3.set_ylabel('Mass Fraction')
        ax3.axhline(y=1.0, color='red', linestyle='--', alpha=0.7)
        
        # 4. Temperature effect (mock)
        temps = np.arange(350, 550, 50)
        gas_yields = 0.15 + 0.1 * (temps - 450) / 100
        
        ax4.plot(temps, gas_yields, 'o-', color='#FF6B6B', linewidth=2, markersize=6)
        ax4.set_title('Temperature Effect (Example)')
        ax4.set_xlabel('Temperature (°C)')
        ax4.set_ylabel('Gas Yield')
        ax4.grid(alpha=0.3)
        
        plt.tight_layout()
        
        # Convert to base64
        img = io.BytesIO()
        plt.savefig(img, format='png', dpi=150, bbox_inches='tight')
        img.seek(0)
        plot_url = base64.b64encode(img.getvalue()).decode()
        plt.close()
        
        return jsonify({'plot': plot_url})
        
    except Exception as e:
        print(f"Visualization error: {e}")  # Debug print
        return jsonify({'error': f'Visualization failed: {str(e)}'}), 500

if __name__ == '__main__':
    load_model()
    
    print("\n" + "="*60)
    print("🚀 STARTING PC-MG-MOE WEB DEMO")
    print("="*60)
    print(f"Model loaded: {'✓' if model_loaded else '✗'}")
    if not model_loaded and model_error:
        print(model_error)
    print("Demo URL: http://localhost:5000")
    print("Optimizer URL: http://localhost:5000/optimize")
    print("Press Ctrl+C to stop the server")
    print("="*60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)