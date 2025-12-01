// src/controllers/ml.controller.ts
import { Request, Response } from 'express';
import * as tf from '@tensorflow/tfjs'; // Make sure this is just '@tensorflow/tfjs' now
import fs from 'fs';
import path from 'path';
import { processAndPrepareData, normalizePredictionInput, denormalizePredictionOutput } from '../utils/dataProcessor';

const MODEL_DIR = './models/employee-performance-model';
const MODEL_SAVE_PATH = `file://${MODEL_DIR}`;
const PARAMS_SAVE_PATH = path.join(MODEL_DIR, 'normalization_params.json');

let trainedModel: tf.LayersModel | null = null;
let normalizationParameters: any = null; // Store normalization params

// Helper: Ensure model directory exists
const ensureModelDir = () => {
  if (!fs.existsSync(MODEL_DIR)) {
    fs.mkdirSync(MODEL_DIR, { recursive: true });
  }
};

// Function to create and compile the model
const createModel = () => {
  const model = tf.sequential();
  // Input layer expecting 6 features (PAA, KSM, TS, CM, AL, GO)
  model.add(tf.layers.dense({ inputShape: [6], units: 64, activation: 'relu' }));
  model.add(tf.layers.dense({ units: 32, activation: 'relu' }));
  // Output layer: single continuous value (GEN AVG)
  model.add(tf.layers.dense({ units: 1 }));
  
  model.compile({
    optimizer: tf.train.adam(0.01), // Learning rate
    loss: 'meanSquaredError',
    metrics: ['mse'],
  });
  return model;
};

// Load model function (for prediction)
async function loadModel() {
  if (trainedModel && normalizationParameters) return trainedModel; // Return if loaded

  try {
    // Check if model exists
    if (!fs.existsSync(path.join(MODEL_DIR, 'model.json'))) {
      throw new Error("Model not found. Please train a model first.");
    }

    console.log('Loading model...');
    trainedModel = await tf.loadLayersModel(MODEL_SAVE_PATH + '/model.json');
    console.log('Model loaded successfully.');

    // Load normalization parameters
    if (fs.existsSync(PARAMS_SAVE_PATH)) {
      console.log('Loading normalization parameters...');
      const rawParams = JSON.parse(fs.readFileSync(PARAMS_SAVE_PATH, 'utf-8'));
      // Reconstruct tensors from saved arrays
      normalizationParameters = {
          inputMin: tf.tensor(rawParams.inputMin),
          inputMax: tf.tensor(rawParams.inputMax),
          labelMin: tf.tensor(rawParams.labelMin),
          labelMax: tf.tensor(rawParams.labelMax)
      };
    } else {
        console.warn('Warning: Normalization parameters not found. Predictions may be inaccurate.');
    }

    return trainedModel;
  } catch (error) {
    console.error('Error loading model:', error);
    trainedModel = null;
    normalizationParameters = null;
    throw error;
  }
}


// Controller: Train Model
export const trainModel = async (req: Request, res: Response) => {
  try {
    if (!req.file) {
      return res.status(400).json({ message: 'No file uploaded.' });
    }

    console.log(`Starting training with file: ${req.file.path}`);
    
    // 1. Process Data
    const {
      trainInputs,
      trainLabels,
      testInputs,
      testLabels,
      normalizationParams,
      featuresUsed
    } = await processAndPrepareData(req.file.path);

    // 2. Create Model
    const model = createModel();

    // 3. Train Model
    // console.log('Training model...');
    // const history = await model.fit(trainInputs, trainLabels, {
    //   batchSize: 32,
    //   epochs: 100, // Increase for better results, takes longer
    //   validationSplit: 0.2,
    //   shuffle: true,
    //   callbacks: tf.node.tensorBoard('./logs') // Optional: visualization
    // });
    // console.log('Training complete.');

    console.log('Training model...');
    const history = await model.fit(trainInputs, trainLabels, {
      batchSize: 32,
      epochs: 100,
      validationSplit: 0.2,
      shuffle: true,
      // callbacks: tf.node.tensorBoard('./logs') // <--- THIS LINE IS COMMENTED OUT OR DELETED
    });
    console.log('Training complete.');

    // 4. Evaluate on Test Set
    const result = model.evaluate(testInputs, testLabels) as tf.Scalar[];
    const testMSE = result[0].dataSync()[0];
    // Simple accuracy proxy for regression (1 - relative error could be better, but MSE is standard)
    // This is a very rough accuracy approximation for display purposes.
    const approxAccuracy = Math.max(0, (1 - testMSE) * 100); 

    // 5. Save Model & Normalization Params
    // ensureModelDir();
    // await model.save(MODEL_SAVE_PATH);

    ensureModelDir();

    // --- DELETE THIS OLD LINE ---
    // await model.save(MODEL_SAVE_PATH);
    // ---------------------------

    // --- PASTE THIS NEW MANUAL SAVE BLOCK ---
    console.log("Saving model manually (pure JS compatibility mode)...");
    // Use a custom handler to get the model artifacts without saving them anywhere yet
    const artifacts = await model.save(tf.io.withSaveHandler(async (data) => data));

    // 1. Handle Weights (if they exist)
    let weightManifest: any[] = [];
    if (artifacts.weightData) {
        const weightsFilename = 'weights.bin';
        const weightsPath = path.join(MODEL_DIR, weightsFilename);
        // Write binary weights to disk
        fs.writeFileSync(weightsPath, Buffer.from(artifacts.weightData));

        // Create the manifest entry so the loader knows where to find the weights
        weightManifest = [{
            paths: [`./${weightsFilename}`], // Path relative to model.json
            weights: artifacts.weightSpecs // Weight specifications
        }];
    }

    // 2. Handle Topology (model.json)
    const modelTopology = artifacts.modelTopology as any;
    // Inject the weights manifest into the topology before saving
    modelTopology.weightsManifest = weightManifest;

    // Write model.json to disk
    fs.writeFileSync(path.join(MODEL_DIR, 'model.json'), JSON.stringify(modelTopology));
    console.log("Model saved successfully to disk.");
    
    // Serialize tensors to arrays for saving to JSON
    const paramsToSave = {
        inputMin: normalizationParams.inputMin.arraySync(),
        inputMax: normalizationParams.inputMax.arraySync(),
        labelMin: normalizationParams.labelMin.arraySync(),
        labelMax: normalizationParams.labelMax.arraySync()
    };
    fs.writeFileSync(PARAMS_SAVE_PATH, JSON.stringify(paramsToSave));

    // Update in-memory references
    trainedModel = model;
    normalizationParameters = normalizationParams;

    // Clean up uploaded file
    fs.unlinkSync(req.file.path);

    res.json({
      message: 'Model trained successfully',
      accuracy: approxAccuracy,
      mse: testMSE,
      features: featuresUsed
    });

  } catch (error: any) {
    console.error('Training error:', error);
    if (req.file && fs.existsSync(req.file.path)) {
      fs.unlinkSync(req.file.path); // Clean up on error
    }
    res.status(500).json({ message: error.message || 'Failed to train model' });
  }
};


// Controller: Predict Performance
export const predictPerformance = async (req: Request, res: Response) => {
  try {
    const { PAA, KSM, TS, CM, AL, GO } = req.body;

    // Basic validation
    if ([PAA, KSM, TS, CM, AL, GO].some(val => val === undefined || val === null || isNaN(val))) {
      return res.status(400).json({ message: 'Missing or invalid input metrics.' });
    }

    // 1. Load Model & Params
    const model = await loadModel();
    if (!normalizationParameters) {
        return res.status(500).json({ message: 'Model loaded but normalization parameters are missing. Cannot predict.' });
    }

    // 2. Prepare Input array
    const inputArray = [Number(PAA), Number(KSM), Number(TS), Number(CM), Number(AL), Number(GO)];

    // 3. Normalize Input
    const normalizedInput = normalizePredictionInput(inputArray, normalizationParameters);

    // 4. Run Prediction
    const normalizedPrediction = model.predict(normalizedInput) as tf.Tensor;

    // 5. Denormalize Output
    const finalPredictionTensor = denormalizePredictionOutput(normalizedPrediction, normalizationParameters);
    const finalPredictionValue = finalPredictionTensor.dataSync()[0];

    // Cleanup tensors (important in TensorFlow.js to prevent memory leaks)
    normalizedInput.dispose();
    normalizedPrediction.dispose();
    finalPredictionTensor.dispose();

    res.json({
      prediction: finalPredictionValue,
      status: 'success'
    });

  } catch (error: any) {
    console.error('Prediction error:', error);
    res.status(500).json({ message: error.message || 'Failed to generate prediction' });
  }
};