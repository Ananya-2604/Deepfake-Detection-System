import os
import librosa
import numpy as np
import matplotlib.pyplot as plt

def convert_folder(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    for file in os.listdir(input_folder):
        if file.endswith((".wav", ".mp3", ".flac")):
            path = os.path.join(input_folder, file)

            y, sr = librosa.load(path, sr=22050)
            mel_spec = librosa.feature.melspectrogram(y=y, sr=sr)
            mel_db = librosa.power_to_db(mel_spec, ref=np.max)

            save_path = os.path.join(output_folder, file + ".png")

            plt.figure(figsize=(3,3))
            plt.axis('off')
            plt.imshow(mel_db, aspect='auto', origin='lower')
            plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
            plt.close()

            print("Saved:", save_path)


# 🔥 CHANGE THESE PATHS
convert_folder("dataset/audio_raw/real", "dataset/audio/real")
convert_folder("dataset/audio_raw/fake", "dataset/audio/fake")