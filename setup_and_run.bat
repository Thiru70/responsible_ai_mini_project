@echo off
echo ============================================
echo  AI-Based Smart Complaint Classifier Setup
echo ============================================

echo [1/4] Installing dependencies...
pip install -r requirements.txt

echo [2/4] Generating dataset...
python dataset\generate_dataset.py

echo [3/4] Training ML model (this may take a minute)...
python backend\train_model.py

echo [4/4] Starting Flask server...
python app.py

pause
