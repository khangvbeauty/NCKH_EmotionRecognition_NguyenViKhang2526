import numpy as np
import librosa
import tensorflow as tf
import pickle
from pathlib import Path
import warnings
import io

warnings.filterwarnings('ignore')


class EmotionPredictor:
    """Dự đoán cảm xúc từ file audio"""

    # Color mapping cho emotions
    EMOTION_COLORS = {
        'angry': '🔴',
        'calm': '💙',
        'disgust': '🟠',
        'fearful': '⚫',
        'happy': '💛',
        'neutral': '🤍',
        'sad': '💜',
        'surprised': '✨'
    }

    # Emoji cho emotions
    EMOTION_EMOJI = {
        'angry': '😠',
        'calm': '😌',
        'disgust': '😒',
        'fearful': '😨',
        'happy': '😊',
        'neutral': '😐',
        'sad': '😢',
        'surprised': '😲'
    }

    def __init__(self, model_path='models/cnn_model_best.h5',
                 scaler_path='models/scaler.pkl',
                 mapping_path='models/emotion_mapping.pkl'):
        """Load model và dependencies"""

        self.model = self._load_model_compat(model_path)

        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)

        with open(mapping_path, 'rb') as f:
            self.emotion_to_idx = pickle.load(f)

        self.idx_to_emotion = {v: k for k, v in self.emotion_to_idx.items()}

        # Audio config
        self.sr = 16000
        self.duration = 3.0
        self.n_mfcc = 40
        self.samples = int(self.sr * self.duration)

    @staticmethod
    def _load_model_compat(model_path):
        """Load model tương thích với mọi version TF/Keras.
        Fix lỗi: \'batch_shape\' không được nhận bởi Keras mới.
        """
        # Thử load thông thường trước (compile=False tránh lỗi optimizer)
        try:
            return tf.keras.models.load_model(model_path, compile=False)
        except Exception:
            pass

        # Nếu thất bại: patch batch_shape → batch_input_shape trong config
        try:
            import h5py, json
            with h5py.File(model_path, 'r') as f:
                model_config = f.attrs.get('model_config')
                if isinstance(model_config, bytes):
                    model_config = model_config.decode('utf-8')

            patched = model_config.replace('"batch_shape"', '"batch_input_shape"')
            config  = json.loads(patched)

            model = tf.keras.models.model_from_json(json.dumps(config))
            model.load_weights(model_path)
            return model
        except Exception as e:
            raise RuntimeError(f"Cannot load model: {e}")

    def load_audio(self, audio_path):
        """Load audio file"""
        try:
            audio, _ = librosa.load(audio_path, sr=self.sr)

            if len(audio) > self.samples:
                audio = audio[:self.samples]
            else:
                audio = np.pad(audio, (0, self.samples - len(audio)))

            return audio, None
        except Exception as e:
            return None, str(e)

    def extract_features(self, audio):
        """Extract MFCC + Delta + Delta-Delta"""
        try:
            # MFCC
            mfcc = librosa.feature.mfcc(y=audio, sr=self.sr, n_mfcc=self.n_mfcc)
            mfcc_mean = np.mean(mfcc, axis=1)
            mfcc_std = np.std(mfcc, axis=1)

            # Delta
            delta = librosa.feature.delta(mfcc)
            delta_mean = np.mean(delta, axis=1)
            delta_std = np.std(delta, axis=1)

            # Delta-Delta
            delta2 = librosa.feature.delta(mfcc, order=2)
            delta2_mean = np.mean(delta2, axis=1)
            delta2_std = np.std(delta2, axis=1)

            # Concatenate
            features = np.concatenate([
                mfcc_mean, mfcc_std,
                delta_mean, delta_std,
                delta2_mean, delta2_std
            ])

            return features, None
        except Exception as e:
            return None, str(e)

    def predict(self, audio_source, source_type='file'):
        """Dự đoán cảm xúc"""

        try:
            if isinstance(audio_source, io.BytesIO):
                audio, _ = librosa.load(audio_source, sr=self.sr)
            else:
                audio, _ = librosa.load(audio_source, sr=self.sr)
        except:
            return {'error': 'Cannot load audio', 'emotion': None, 'confidence': 0, 'probabilities': {}, 'emoji': ''}

        if len(audio) > self.samples:
            audio = audio[:self.samples]
        else:
            audio = np.pad(audio, (0, self.samples - len(audio)))

        try:
            mfcc = librosa.feature.mfcc(y=audio, sr=self.sr, n_mfcc=self.n_mfcc)
            mfcc_mean = np.mean(mfcc, axis=1)
            mfcc_std = np.std(mfcc, axis=1)

            delta = librosa.feature.delta(mfcc)
            delta_mean = np.mean(delta, axis=1)
            delta_std = np.std(delta, axis=1)

            delta2 = librosa.feature.delta(mfcc, order=2)
            delta2_mean = np.mean(delta2, axis=1)
            delta2_std = np.std(delta2, axis=1)

            features = np.concatenate([mfcc_mean, mfcc_std, delta_mean, delta_std, delta2_mean, delta2_std])
        except:
            return {'error': 'Feature extraction failed', 'emotion': None, 'confidence': 0, 'probabilities': {},
                    'emoji': ''}

        features = self.scaler.transform([features])[0]
        probs = self.model.predict(features.reshape(1, -1), verbose=0)[0]
        emotion_idx = np.argmax(probs)
        emotion = self.idx_to_emotion[emotion_idx]
        confidence = float(probs[emotion_idx])

        probabilities = {self.idx_to_emotion[i]: float(probs[i]) for i in range(len(self.emotion_to_idx))}

        return {
            'error': None,
            'emotion': emotion,
            'confidence': confidence,
            'probabilities': probabilities,
            'emoji': self.EMOTION_EMOJI.get(emotion, '😐'),
            'color': self.EMOTION_COLORS.get(emotion, '💙')
        }
    def get_emotion_description(self, emotion):
        """Get description for emotion"""
        descriptions = {
            'angry': 'Tức giận - Biểu hiện sự giận dữ, bực bội',
            'calm': 'Bình tĩnh - Trạng thái yên tĩnh, thư giãn',
            'disgust': 'Kinh tởm - Cảm giác chán ghét, khó chịu',
            'fearful': 'Sợ hãi - Trạng thái lo sợ, e ngại',
            'happy': 'Vui vẻ - Biểu hiện hạnh phúc, niềm nở',
            'neutral': 'Trung lập - Biểu hiện không cảm xúc rõ rệt',
            'sad': 'Buồn bã - Trạng thái buồn, chán nản',
            'surprised': 'Ngạc nhiên - Cảm giác bất ngờ, tá hỏa'
        }
        return descriptions.get(emotion, '')