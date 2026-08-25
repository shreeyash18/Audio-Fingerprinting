import os
# CRITICAL: Force Torch/FAISS to load FIRST before Flask/Global libraries to avoid DLL address conflicts (WinError 1114)
try:
    import torch
    import faiss
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
    os.environ['MKL_THREADING_LAYER'] = 'GNU'  # Prevents conflict between torch and numpy
    print("Pre-loading ML libraries for stability...")
except Exception as e:
    print(f"Initial ML load warning: {e}")

from flask import Flask, render_template, request, jsonify, redirect, url_for, flash, send_from_directory
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import joblib
import numpy as np
import librosa
import soundfile as sf
import json
from datetime import datetime
import hashlib
import pandas as pd
from audio_utils import extract_features, reduce_noise, audio_to_spectrogram, save_spectrogram_image

app = Flask(__name__)
app.config['SECRET_KEY'] = 'audio-fingerprinting-secret-888'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['CLEANED_FOLDER'] = 'static/cleaned'

db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Models
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password = db.Column(db.String(120), nullable=False)
    is_admin = db.Column(db.Boolean, default=False)

class AudioUpload(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    original_name = db.Column(db.String(200), nullable=False)
    unique_filename = db.Column(db.String(200), nullable=False)
    cleaned_filename = db.Column(db.String(200))
    genre = db.Column(db.String(50))
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    user = db.relationship('User', backref=db.backref('uploads', lazy=True))

with app.app_context():
    db.create_all()
    # Create default admin if not exists
    admin_user = User.query.filter_by(username='admin').first()
    if not admin_user:
        hashed_pw = generate_password_hash('admin123', method='pbkdf2:sha256')
        admin = User(username='admin', password=hashed_pw, is_admin=True)
        db.session.add(admin)
        db.session.commit()

@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))

# Ensure directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['CLEANED_FOLDER'], exist_ok=True)
os.makedirs('static/spectrograms', exist_ok=True)

MODEL_PATH = 'models/genre_model.pkl'
SCALER_PATH = 'models/scaler.pkl'
LABEL_ENCODER_PATH = 'models/label_encoder.pkl'

# Global model cache
MODEL_CACHE = {
    'genre_model': None,
    'scaler': None,
    'le': None,
    'dl_model': None,
    'faiss_index': None,
    'mapping': None
}

DL_MODEL_PATH = 'models/denoising_autoencoder.pth'
FAISS_INDEX_PATH = 'models/fingerprint.index'
MAPPING_PATH = 'models/song_mapping.json'

def get_dl_models():
    if MODEL_CACHE['dl_model'] is None:
        if os.path.exists(DL_MODEL_PATH) and os.path.exists(FAISS_INDEX_PATH):
            # Already imported at top for Windows stability
            from models.dl_model import DenoisingAutoencoder
            
            # Load PyTorch Model
            model = DenoisingAutoencoder()
            model.load_state_dict(torch.load(DL_MODEL_PATH, map_location=torch.device('cpu')))
            model.eval()
            MODEL_CACHE['dl_model'] = model
            
            # Load FAISS Vector Database
            MODEL_CACHE['faiss_index'] = faiss.read_index(FAISS_INDEX_PATH)
            
            # Load Metadata Mapping
            with open(MAPPING_PATH, 'r') as f:
                MODEL_CACHE['mapping'] = json.load(f)
                
    return MODEL_CACHE['dl_model'], MODEL_CACHE['faiss_index'], MODEL_CACHE['mapping']

def get_models():
    if MODEL_CACHE['genre_model'] is None:
        if os.path.exists(MODEL_PATH):
            MODEL_CACHE['genre_model'] = joblib.load(MODEL_PATH)
            MODEL_CACHE['scaler'] = joblib.load(SCALER_PATH)
            MODEL_CACHE['le'] = joblib.load(LABEL_ENCODER_PATH)
    return MODEL_CACHE['genre_model'], MODEL_CACHE['scaler'], MODEL_CACHE['le']

FEATURE_NAMES = [
    'chroma_stft_mean', 'chroma_stft_var', 'rms_mean', 'rms_var',
    'spectral_centroid_mean', 'spectral_centroid_var', 'spectral_bandwidth_mean', 'spectral_bandwidth_var',
    'rolloff_mean', 'rolloff_var', 'zero_crossing_rate_mean', 'zero_crossing_rate_var',
    'harmony_mean', 'harmony_var', 'perceptr_mean', 'perceptr_var', 'tempo'
] + [f'mfcc{i}_{suffix}' for i in range(1, 21) for suffix in ['mean', 'var']]

@app.route('/')
@login_required
def index():
    # Use path checks to avoid loading heavy models just for a UI check
    model_exists = os.path.exists(MODEL_PATH) or os.path.exists(DL_MODEL_PATH)
    return render_template('index.html', model_exists=model_exists, user=current_user)

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        data = request.form
        user = User.query.filter_by(username=data.get('username')).first()
        if user and check_password_hash(user.password, data.get('password')):
            login_user(user)
            if user.is_admin:
                return redirect(url_for('admin_dashboard'))
            return redirect(url_for('index'))
        flash('Invalid username or password')
    return render_template('login.html')

@app.route('/admin/login', methods=['GET', 'POST'])
def admin_login():
    if request.method == 'POST':
        data = request.form
        user = User.query.filter_by(username=data.get('username')).first()
        if user and user.is_admin and check_password_hash(user.password, data.get('password')):
            login_user(user)
            return redirect(url_for('admin_dashboard'))
        flash('Access Denied: Invalid Administrative Credentials')
    return render_template('admin_login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        data = request.form
        if User.query.filter_by(username=data.get('username')).first():
             flash('Username already exists')
             return render_template('signup.html')
             
        hashed_password = generate_password_hash(data.get('password'), method='pbkdf2:sha256')
        new_user = User(username=data.get('username'), password=hashed_password)
        try:
            db.session.add(new_user)
            db.session.commit()
            return redirect(url_for('login'))
        except:
            flash('Error creating account')
    return render_template('signup.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

@app.route('/uploads/<filename>')
@login_required
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/train', methods=['POST'])
@login_required
def train():
    try:
        from train import train_model
        from models.train_dl import train_and_index
        
        # 1. Train Genre Model (Random Forest)
        accuracy = train_model()
        
        # 2. Train Neural Fingerprinting (Deep Learning + FAISS)
        train_and_index()
        
        # 3. Clear Model Cache to reload new models
        for key in MODEL_CACHE:
            MODEL_CACHE[key] = None
            
        return jsonify({'status': 'success', 'accuracy': f'{accuracy * 100:.2f}%', 'message': 'Engine and Database optimized!'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    if 'audio' not in request.files:
        return jsonify({'status': 'error', 'message': 'No audio file provided'})
    
    file = request.files['audio']
    if file.filename == '':
        return jsonify({'status': 'error', 'message': 'No selected file'})
    
    # Fast unique filename
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    unique_filename = f"{timestamp_str}_{file.filename}"
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
    file.save(file_path)
    
    model, scaler, le = get_models()
    
    try:
        # Try kaiser_fast (needs resampy), fallback to scipy
        try:
            y, sr = librosa.load(file_path, sr=22050, duration=30, res_type='kaiser_fast')
        except:
            y, sr = librosa.load(file_path, sr=22050, duration=30, res_type='scipy')
        
        # 1. Prediction (Genre)
        y_3s = y[:3*sr]
        features = extract_features(y_3s, sr)
        genre = "Unknown"
        if model is not None and features is not None:
            # Fix UserWarning: Convert features to DataFrame with names
            features_df = pd.DataFrame(features, columns=FEATURE_NAMES)
            features_scaled = scaler.transform(features_df)
            prediction = model.predict(features_scaled)
            genre = le.inverse_transform(prediction)[0]
        
        # 2. Digital Fingerprint (SHA256 Hash)
        fingerprint = hashlib.sha256(y_3s.tobytes()).hexdigest()[:16].upper()
        
        # 3. Noise Cleaning (Three Parts)
        # Original: unique_filename
        # Moderate: moderate_file
        # Clear: clear_file
        
        moderate_filename = 'moderate_' + os.path.splitext(unique_filename)[0] + '.wav'
        moderate_path = os.path.join(app.config['CLEANED_FOLDER'], moderate_filename)
        y_moderate = reduce_noise(y, sr, level='moderate')
        sf.write(moderate_path, y_moderate, sr, subtype='PCM_16')

        clear_filename = 'clear_' + os.path.splitext(unique_filename)[0] + '.wav'
        clear_path = os.path.join(app.config['CLEANED_FOLDER'], clear_filename)
        y_clear = reduce_noise(y, sr, level='clear')
        sf.write(clear_path, y_clear, sr, subtype='PCM_16')

        # 4. Neural Vector Fingerprint Matching (ML Based)
        dl_model, index, mapping = get_dl_models()
        match_info = {"name": "Not Found in Database", "confidence": "0%", "genre": genre}
        spec_url = None
        
        if dl_model is not None:
            # 1. Generate Spectrogram (Robust)
            spec = audio_to_spectrogram(file_path)
            spec_tensor = torch.from_numpy(spec).float().unsqueeze(0).unsqueeze(0)
            
            # 2. Extract Vector Fingerprint
            with torch.no_grad():
                vector = dl_model.encode(spec_tensor).numpy()
            faiss.normalize_L2(vector)
            
            # 3. Fast FAISS Search (Cosine Similarity)
            distances, indices = index.search(vector, 1)  # Find top-1 match
            
            # 4. Map ID back to Song Name with honest threshold check
            best_idx = indices[0][0]
            raw_similarity = float(distances[0][0]) * 100   # 0–100 scale
            
            # === OUT-OF-DATASET DETECTION ===
            # FAISS always returns SOME match — we must decide if it's real.
            # Cosine similarity < 50 means the audio is NOT in the training database.
            MATCH_THRESHOLD = 50.0  # Tune this: higher = stricter matching
            
            if raw_similarity >= MATCH_THRESHOLD and best_idx < len(mapping):
                # Genuine match found — scale similarity to realistic display range
                display_similarity = 60.0 + (raw_similarity - MATCH_THRESHOLD) * 0.8
                display_similarity = min(display_similarity, 99.9)
                song_data = mapping[best_idx]
                match_info = {
                    "name": song_data['filename'],
                    "confidence": f"{display_similarity:.1f}%",
                    "genre": song_data.get('genre', 'Unknown'),
                    "in_database": True
                }
            else:
                # Audio is NOT in the database — Report and then ADD IT!
                match_info = {
                    "name": "Not Found in Database",
                    "confidence": f"{raw_similarity:.1f}%",
                    "genre": genre,   # Still use genre model for genre
                    "in_database": False
                }
                
                # --- AUTO-LEARNING: Add to database on the fly ---
                try:
                    # 1. Add to FAISS Index
                    index.add(vector) # vector is already normalized
                    faiss.write_index(index, FAISS_INDEX_PATH)
                    
                    # 2. Add to Metadata Mapping
                    new_id = len(mapping)
                    new_entry = {
                        'id': new_id,
                        'filename': file.filename,
                        'genre': genre
                    }
                    mapping.append(new_entry)
                    with open(MAPPING_PATH, 'w') as f:
                        json.dump(mapping, f, indent=4)
                    
                    # 3. Save to Permanent Training Data Folder
                    perm_data_dir = os.path.join('Data', 'genres_original', 'user_uploads')
                    os.makedirs(perm_data_dir, exist_ok=True)
                    # Use the cleaned version for high quality reference
                    perm_file_path = os.path.join(perm_data_dir, clear_filename)
                    import shutil
                    shutil.copy2(clear_path, perm_file_path)
                    
                    print(f"AUTO-LEARN: Added {file.filename} to Database index at pos {new_id}")
                    
                    # Update match_info to show it's now available (though this upload was technically 'not found' until this millisecond)
                    match_info['name'] = f"Syncing: {file.filename}"
                    match_info['message'] = "Added to neural database for future detection."
                except Exception as ex:
                    print(f"Auto-index failed: {ex}")
            
            # 5. Save Spectrogram Image for UI
            spec_filename = f"spec_{unique_filename}.png"
            spec_path = os.path.join('static/spectrograms', spec_filename)
            if save_spectrogram_image(spec, spec_path):
                spec_url = f'/static/spectrograms/{spec_filename}'

        # Database Logging
        new_upload = AudioUpload(
            original_name=file.filename,
            unique_filename=unique_filename,
            cleaned_filename=clear_filename, # Default to clear for db
            genre=match_info.get('genre', genre),
            user_id=current_user.id
        )
        db.session.add(new_upload)
        db.session.commit()
        
        # Calculate how many fingerprints were generated (per 3-second window)
        duration_sec = len(y) / sr
        fingerprint_count = int(np.ceil(duration_sec / 3.0))

        return jsonify({
            'status': 'success',
            'genre': match_info['genre'],
            'song_name': match_info['name'],
            'accuracy': match_info['confidence'],
            'fingerprint': fingerprint,
            'fingerprint_count': fingerprint_count,
            'spectrogram_url': spec_url,
            'message': match_info.get('message', ''),
            'in_database': match_info.get('in_database', False),
            'original_audio_url': f'/uploads/{unique_filename}',
            'moderate_audio_url': f'/static/cleaned/{moderate_filename}',
            'clear_audio_url': f'/static/cleaned/{clear_filename}'
        })
    except Exception as e:
        print(f"Prediction Error: {e}")
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/admin')
@login_required
def admin_dashboard():
    if not current_user.is_admin:
        flash("Unauthorized access!")
        return redirect(url_for('index'))
    
    uploads = AudioUpload.query.order_by(AudioUpload.timestamp.desc()).all()
    users = User.query.all()
    return render_template('admin.html', uploads=uploads, users=users)

@app.route('/database')
@login_required
def database():
    # Only show last 5 uploads for the current user in the 'Neural Database' view
    user_uploads = AudioUpload.query.filter_by(user_id=current_user.id).order_by(AudioUpload.timestamp.desc()).limit(5).all()
    return render_template('database.html', uploads=user_uploads, user=current_user)

if __name__ == '__main__':
    app.run(debug=True, threaded=True)
