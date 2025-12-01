// src/utils/dataProcessor.ts
import * as tf from '@tensorflow/tfjs';
import csv from 'csv-parser';
import fs from 'fs';

interface EmployeeData {
  PAA: number;
  KSM: number;
  TS: number;
  CM: number;
  AL: number;
  GO: number;
  'GEN AVG': number; // Target variable
}

const features = ['PAA', 'KSM', 'TS', 'CM', 'AL', 'GO'];
const target = 'GEN AVG';

export async function processAndPrepareData(filePath: string) {
  const rawData: EmployeeData[] = [];

  await new Promise<void>((resolve, reject) => {
    fs.createReadStream(filePath)
      .pipe(csv())
      .on('data', (row) => {
        // Basic type conversion and filtering for valid rows
        const parsedRow: any = {};
        let isValid = true;
        for (const feature of [...features, target]) {
          const value = parseFloat(row[feature]);
          if (isNaN(value)) {
            isValid = false;
            break;
          }
          parsedRow[feature] = value;
        }
        if (isValid) {
          rawData.push(parsedRow as EmployeeData);
        }
      })
      .on('end', () => {
        console.log('CSV file successfully processed');
        resolve();
      })
      .on('error', (error) => {
        console.error('Error processing CSV:', error);
        reject(error);
      });
  });

  if (rawData.length === 0) {
    throw new Error('No valid data found in the CSV file.');
  }

  // Shuffle data
  tf.util.shuffle(rawData);

  const inputs = rawData.map(d => features.map(f => d[f as keyof EmployeeData]));
  const labels = rawData.map(d => d[target]);

  const inputTensor = tf.tensor2d(inputs);
  const labelTensor = tf.tensor2d(labels, [labels.length, 1]);

  // Normalize data (Min-Max Scaling)
  // This is a simplified example. For a real app, you'd save the min/max values from training
  // and use them for prediction.
  const inputMax = inputTensor.max(0);
  const inputMin = inputTensor.min(0);
  const labelMax = labelTensor.max(0);
  const labelMin = labelTensor.min(0);

  const normalizedInputs = inputTensor.sub(inputMin).div(inputMax.sub(inputMin));
  const normalizedLabels = labelTensor.sub(labelMin).div(labelMax.sub(labelMin));

  // Split into training and testing sets (e.g., 80/20 split)
  const trainingSize = Math.floor(normalizedInputs.shape[0] * 0.8);
  const trainInputs = normalizedInputs.slice(0, trainingSize);
  const testInputs = normalizedInputs.slice(trainingSize);
  const trainLabels = normalizedLabels.slice(0, trainingSize);
  const testLabels = normalizedLabels.slice(trainingSize);

  return {
    trainInputs,
    trainLabels,
    testInputs,
    testLabels,
    normalizationParams: { inputMin, inputMax, labelMin, labelMax }, // Save these for prediction
    featuresUsed: features
  };
}

// Function to normalize single prediction input
export function normalizePredictionInput(input: number[], normalizationParams: any) {
  const inputTensor = tf.tensor2d([input]);
  const normalizedInput = inputTensor.sub(normalizationParams.inputMin).div(normalizationParams.inputMax.sub(normalizationParams.inputMin));
  return normalizedInput;
}

// Function to denormalize predicted output
export function denormalizePredictionOutput(normalizedOutput: tf.Tensor, normalizationParams: any) {
  const denormalizedOutput = normalizedOutput.mul(normalizationParams.labelMax.sub(normalizationParams.labelMin)).add(normalizationParams.labelMin);
  return denormalizedOutput;
}