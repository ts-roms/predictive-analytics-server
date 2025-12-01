// src/routes/ml.routes.ts
import { Router } from 'express';
import multer from 'multer';
import { trainModel, predictPerformance } from '../controllers/ml.controller';

const router = Router();
const upload = multer({ dest: 'uploads/' }); // Temporary storage for uploaded files

router.post('/train', upload.single('data'), trainModel);
router.post('/predict', predictPerformance);

export default router;