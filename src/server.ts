// src/server.ts
import 'dotenv/config';
import express from 'express';
import cors from 'cors';
import mlRoutes from './routes/ml.routes';

const app = express();
const PORT = process.env.PORT || 5000;

// Middleware
app.use(cors()); // Allow cross-origin requests
app.use(express.json()); // Parse JSON request bodies

// API Routes
app.use('/api/ml', mlRoutes); // Prefix all ML routes with /api/ml

// Basic home route.
app.get('/', (req, res) => {
  res.send('Employee Performance Backend is running!');
});

app.listen(PORT, () => {
  console.log(`Server running on http://localhost:${PORT}`);
});