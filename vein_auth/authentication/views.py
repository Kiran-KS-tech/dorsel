from django.shortcuts import render, redirect
from django.core.files.storage import default_storage
from django.core.files.base import ContentFile
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.forms import AuthenticationForm
from django.contrib.auth.decorators import login_required
from django.conf import settings
import tensorflow as tf
from PIL import Image
import numpy as np
import cv2
import pickle
import os
from scipy.signal import convolve2d
from sklearn.preprocessing import LabelEncoder
import math
import subprocess

# --- Utilities and Feature Extraction ---

def normalize_data(x, low=0, high=1, data_type=None):
    x = np.asarray(x, dtype=np.float64)
    min_x, max_x = np.min(x), np.max(x)
    if max_x == min_x:
        return np.full(x.shape, low, dtype=np.float64 if data_type is None else data_type)
    x = (x - float(min_x)) / float((max_x - min_x))
    x = x * (high - low) + low
    if data_type is None:
        return np.asarray(x, dtype=np.float64)
    return np.asarray(x, dtype=data_type)

def remove_hair(image, kernel_size):
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    kernel = np.ones((kernel_size, kernel_size), np.float32)
    normalized_kernel = kernel / (kernel_size**2)
    hair_remove = convolve2d(image, normalized_kernel, mode='same', fillvalue=0)
    return hair_remove

def compute_curvature(image, sigma):
    winsize = np.ceil(4 * sigma)
    window = np.arange(-winsize, winsize + 1)
    X, Y = np.meshgrid(window, window)
    G = 1.0 / (2 * math.pi * sigma ** 2)
    G *= np.exp(-(X ** 2 + Y ** 2) / (2 * sigma ** 2))

    G1_0 = (-X / (sigma ** 2)) * G
    G2_0 = ((X ** 2 - sigma ** 2) / (sigma ** 4)) * G
    G1_90 = G1_0.T
    G2_90 = G2_0.T
    hxy = ((X * Y) / (sigma ** 8)) * G

    import scipy.ndimage as ndimage
    image_g1_0 = 0.1 * ndimage.convolve(image, G1_0, mode='nearest')
    image_g2_0 = 10 * ndimage.convolve(image, G2_0, mode='nearest')
    image_g1_90 = 0.1 * ndimage.convolve(image, G1_90, mode='nearest')
    image_g2_90 = 10 * ndimage.convolve(image, G2_90, mode='nearest')
    fxy = ndimage.convolve(image, hxy, mode='nearest')
    image_g1_45 = 0.5 * np.sqrt(2) * (image_g1_0 + image_g1_90)
    image_g1_m45 = 0.5 * np.sqrt(2) * (image_g1_0 - image_g1_90)
    image_g2_45 = 0.5 * image_g2_0 + fxy + 0.5 * image_g2_90
    image_g2_m45 = 0.5 * image_g2_0 - fxy + 0.5 * image_g2_90

    return np.dstack([
        (image_g2_0 / ((1 + image_g1_0 ** 2) ** (1.5))),
        (image_g2_90 / ((1 + image_g1_90 ** 2) ** (1.5))),
        (image_g2_45 / ((1 + image_g1_45 ** 2) ** (1.5))),
        (image_g2_m45 / ((1 + image_g1_m45 ** 2) ** (1.5))),
    ])

def binaries(G):
    valid_pixels = G[G > 0]
    if valid_pixels.size == 0:
        return np.zeros_like(G)
    median = np.median(valid_pixels)
    Gbool = G > median
    return Gbool.astype(np.float64)

def connect_profile_1d(vein_prob_1d):
    if len(vein_prob_1d) < 5: return vein_prob_1d
    return np.amin([np.amax([vein_prob_1d[3:-1], vein_prob_1d[4:]], axis=0),
                   np.amax([vein_prob_1d[1:-3], vein_prob_1d[:-4]], axis=0)], axis=0)

def connect_centres(vein_score):
    connected_center = np.zeros(vein_score.shape, dtype='float64')
    sum_score = vein_score[..., 0] + vein_score[..., 1] + vein_score[..., 2] + vein_score[..., 3]
    
    for index in range(sum_score.shape[0]):
        connected_center[index, 2:-2, 0] = connect_profile_1d(sum_score[index, :])

    for index in range(sum_score.shape[1]):
        connected_center[2:-2, index, 1] = connect_profile_1d(sum_score[:, index])

    i, j = np.indices(sum_score.shape)
    border = np.zeros((2,), dtype='float64')
    for index in range(-sum_score.shape[0] + 5, sum_score.shape[1] - 4):
        connected_center[:, :, 2][i == (j - index)] = np.hstack(
            [border, connect_profile_1d(sum_score.diagonal(index)), border])

    Vud = np.flipud(sum_score)
    Cdud = np.flipud(connected_center[:, :, 3])
    for index in reversed(range(sum_score.shape[1] - 5, -sum_score.shape[0] + 4, -1)):
        Cdud[:, :][i == (j - index)] = np.hstack([border, connect_profile_1d(Vud.diagonal(index)), border])

    return connected_center

def profile_score_1d(profile_1d):
    threshold_1d = (profile_1d > 0).astype(int)
    diff = threshold_1d[1:] - threshold_1d[:-1]
    starts = np.argwhere(diff > 0).flatten() + 1
    ends = np.argwhere(diff < 0).flatten() + 1
    if threshold_1d[0]:
        starts = np.insert(starts, 0, 0)
    if threshold_1d[-1]:
        ends = np.append(ends, len(profile_1d))

    score_1d = np.zeros_like(profile_1d)
    if starts.size == 0:
        return score_1d
    for start, end in zip(starts, ends):
        chunk = profile_1d[int(start):int(end)]
        if chunk.size > 0:
            maximum_idx = np.argmax(chunk)
            score_1d[start + maximum_idx] = chunk[maximum_idx] * (end - start)
    return score_1d

def compute_vein_score(k):
    score = np.zeros(k.shape, dtype='float64')
    for index in range(k.shape[0]):
        score[index, :, 0] += profile_score_1d(k[index, :, 0])
    for index in range(k.shape[1]):
        score[:, index, 1] += profile_score_1d(k[:, index, 1])
    
    curve2 = k[:, :, 2]
    i, j = np.indices(curve2.shape)
    for index in range(-curve2.shape[0] + 1, curve2.shape[1]):
        score[i == (j - index), 2] += profile_score_1d(curve2.diagonal(index))

    curve3 = np.flipud(k[:, :, 3])
    Vud = np.flipud(score)
    for index in reversed(range(curve3.shape[1] - 1, -curve3.shape[0], -1)):
        Vud[i == (j - index), 3] += profile_score_1d(curve3.diagonal(index))
    return score

def vein_pattern(image, kernel_size, sigma):
    data = np.asarray(image, dtype=np.float64)
    filter_data = remove_hair(data, kernel_size)
    preprocessed_data = normalize_data(filter_data, 0, 255)
    kappa = compute_curvature(preprocessed_data, sigma=sigma)
    score = compute_vein_score(kappa)
    conect_score = connect_centres(score)
    threshold = binaries(np.amax(conect_score, axis=2))
    return np.multiply(image, threshold, dtype=np.float64)

# --- Model Loading and Global Logic ---

def get_label_encoder():
    # Helper to reconstruct label encoder if needed
    # Ideally find where these classes are defined or saved
    le = LabelEncoder()
    # Placeholder: this should be loaded from a saved file if possible
    # For now, we try to see if 'veinpattern' directory exists to infer classes
    vp_dir = os.path.join(settings.BASE_DIR, 'veinpattern')
    if os.path.exists(vp_dir):
        classes = sorted([d for d in os.listdir(vp_dir) if os.path.isdir(os.path.join(vp_dir, d))])
        if classes:
            le.fit(classes)
    return le

def load_svm_model():
    model_path = os.path.join(settings.BASE_DIR, 'Svm_model.pkl')
    if os.path.exists(model_path):
        with open(model_path, 'rb') as f:
            return pickle.load(f)
    return None

def load_cnn_model():
    model_path = os.path.join(settings.BASE_DIR, 'cnn_model.h5')
    if os.path.exists(model_path):
        try:
            return tf.keras.models.load_model(model_path)
        except Exception as e:
            print(f"Error loading CNN model: {e}")
    return None

# --- Django Views ---

def home_page(request):
    return render(request, 'home.html')

def about_view(request):
    return render(request, 'about.html')

def register_view(request):
    from .forms import RegistrationForm # local import to avoid circular dependencies if any
    if request.method == 'POST':
        form = RegistrationForm(request.POST)
        if form.is_valid():
            form.save()
            return redirect('login')
    else:
        form = RegistrationForm()
    return render(request, 'register.html', {'form': form})

def login_view(request):
    if request.method == 'POST':
        form = AuthenticationForm(request, data=request.POST)
        if form.is_valid():
            username = form.cleaned_data.get('username')
            password = form.cleaned_data.get('password')
            user = authenticate(username=username, password=password)
            if user is not None:
                login(request, user)
                return redirect('home')
    else:
        form = AuthenticationForm()
    return render(request, 'login.html', {'form': form})

def logout_view(request):
    logout(request)
    return redirect('login')

@login_required(login_url='login')
def upload_and_authenticate(request):
    if request.method == 'POST' and request.FILES.get('image'):
        image = request.FILES['image']
        file_name = default_storage.save(image.name, ContentFile(image.read()))
        image_path = default_storage.path(file_name)

        try:
            img = Image.open(image_path)
            img = img.resize((224, 224))
            img_array = np.array(img)

            if len(img_array.shape) == 2:
                img_array = np.stack((img_array,) * 3, axis=-1)
            
            # Ensure 3 channels if it was RGBA
            if img_array.shape[2] == 4:
                img_array = img_array[:, :, :3]

            img_array = np.expand_dims(img_array, axis=0)

            if 'enable_extraction' in request.POST:
                resized_img = cv2.resize(img_array[0], (224, 224))
                if len(resized_img.shape) == 3:
                     gray_img = cv2.cvtColor(resized_img.astype(np.uint8), cv2.COLOR_RGB2GRAY)
                else:
                     gray_img = resized_img
                
                extracted = vein_pattern(gray_img, 6, 8)
                img_array = np.expand_dims(extracted, axis=0)
                img_array = np.expand_dims(img_array, axis=-1)
                img_array = np.repeat(img_array, 3, axis=-1)

            cnn_model = load_cnn_model()
            svm_model = load_svm_model()
            label_encoder = get_label_encoder()

            if cnn_model is None or svm_model is None:
                 return render(request, 'result.html', {'result': 'Error', 'message': 'Models not found on server.'})

            # The CNN model returns probabilities (softmax). 
            # We need the 128-dimensional features for the SVM.
            feature_extractor = tf.keras.Model(inputs=cnn_model.input, outputs=cnn_model.layers[-2].output)
            features = feature_extractor.predict(img_array)
            svm_probabilities = svm_model.predict_proba(features)
            predicted_class_index = np.argmax(svm_probabilities)
            
            if predicted_class_index < len(label_encoder.classes_):
                predicted_class_label = label_encoder.classes_[predicted_class_index]
            else:
                predicted_class_label = "Unknown"
                
            predicted_class_probability = svm_probabilities[0, predicted_class_index]

            if predicted_class_probability > 0.05:
                return render(request, 'result.html', {'result': 'Success', 'label': predicted_class_label})
            else:
                return render(request, 'result.html', {'result': 'Failed'})
        except Exception as e:
            return render(request, 'result.html', {'result': 'Error', 'message': str(e)})
        finally:
            if os.path.exists(image_path):
                os.remove(image_path)
                
    return render(request, 'upload.html')

@login_required(login_url='login')
def register_vein(request):
    if request.method == 'POST':
        images = request.FILES.getlist('images')
        if not images:
            return render(request, 'register_vein.html', {'error': 'No images uploaded.'})
        
        user_dir = os.path.join(settings.BASE_DIR, 'veinpattern', request.user.username)
        os.makedirs(user_dir, exist_ok=True)
        
        for img in images:
            # Clean filename and save
            sanitized_name = "".join([c for c in img.name if c.isalnum() or c in ('.','_')]).strip()
            path = os.path.join(user_dir, sanitized_name)
            with open(path, 'wb+') as destination:
                for chunk in img.chunks():
                    destination.write(chunk)
        
        return render(request, 'register_vein.html', {
            'success': f'Successfully registered {len(images)} images. Please retrain the system to apply changes.'
        })
    
    return render(request, 'register_vein.html')

@login_required(login_url='login')
def retrain_model_view(request):
    if request.method == 'POST':
        try:
            script_path = os.path.join(settings.BASE_DIR, 'train_cnn.py')
            # Run training script
            process = subprocess.run(['python', script_path], capture_output=True, text=True, cwd=settings.BASE_DIR)
            
            if process.returncode == 0:
                return render(request, 'retrain.html', {
                    'status': 'Success', 
                    'message': 'AI Models have been updated. You can now use the new authentications.'
                })
            else:
                return render(request, 'retrain.html', {
                    'status': 'Error', 
                    'message': f'Training failed: {process.stderr}'
                })
        except Exception as e:
            return render(request, 'retrain.html', {'status': 'Error', 'message': str(e)})
            
    return render(request, 'retrain.html')
