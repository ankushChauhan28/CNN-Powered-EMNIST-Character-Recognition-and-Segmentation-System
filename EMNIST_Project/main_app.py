# main_app.py

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow logs

import tkinter as tk
from tkinter import filedialog, Canvas, Toplevel, messagebox
from PIL import Image, ImageTk, ImageOps
import numpy as np
import cv2
import tensorflow as tf
import json
from datetime import datetime

# Load EMNIST model
model = tf.keras.models.load_model("emnist_cnn_model.keras")

# Initialize history file if not exists
if not os.path.exists('prediction_history.json'):
    with open('prediction_history.json', 'w') as f:
        json.dump([], f)

# Function to center window
def center_window(win, width, height):
    screen_width = win.winfo_screenwidth()
    screen_height = win.winfo_screenheight()
    x = (screen_width // 2) - (width // 2)
    y = (screen_height // 2) - (height // 2)
    win.geometry(f"{width}x{height}+{x}+{y}")

# Main window
root = tk.Tk()
root.title("🖋️ EMNIST Handwritten Character Classifier")
center_window(root, 450, 600)
root.configure(bg="#f5f5f5")

# Common font
FONT = ("Helvetica", 14)

# Status bar
status_var = tk.StringVar()
status_var.set("Welcome to EMNIST Classifier")

# Predict Function
def predict_image(img_array):
    img_array = img_array.reshape(1, 28, 28, 1) / 255.0
    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions)
    save_prediction(str(predicted_class))
    status_var.set(f"Predicted Class: {predicted_class}")
    messagebox.showinfo("Prediction", f"Predicted Class: {predicted_class}")

# Save prediction history
def save_prediction(result):
    with open('prediction_history.json', 'r') as f:
        history = json.load(f)
    history.append({'prediction': result, 'time': str(datetime.now())})
    if len(history) > 5:
        history = history[-5:]
    with open('prediction_history.json', 'w') as f:
        json.dump(history, f)

# Show history popup
def show_history():
    with open('prediction_history.json', 'r') as f:
        history = json.load(f)
    history_text = "\n".join([f"{item['time']} → {item['prediction']}" for item in history])
    if not history_text:
        history_text = "No prediction history available."
    messagebox.showinfo("Prediction History (Last 5)", history_text)

# Upload Image
def upload_image():
    file_path = filedialog.askopenfilename()
    if file_path:
        img = Image.open(file_path).convert('L').resize((28, 28))
        img_array = np.array(img)
        predict_image(img_array)

# Draw Canvas
def open_draw_canvas():
    draw_window = Toplevel(root)
    draw_window.title("🖌️ Draw Character")
    center_window(draw_window, 320, 370)
    draw_window.configure(bg="#f5f5f5")

    canvas = Canvas(draw_window, width=280, height=280, bg='black')
    canvas.pack(pady=10)

    last_x, last_y = None, None

    def draw(event):
        nonlocal last_x, last_y
        if last_x and last_y:
            canvas.create_line((last_x, last_y, event.x, event.y),
                               fill='white', width=20, capstyle=tk.ROUND, smooth=tk.TRUE)
        last_x, last_y = event.x, event.y

    def reset(event):
        nonlocal last_x, last_y
        last_x, last_y = None, None

    def save_canvas():
        canvas.postscript(file="drawn_char.eps")
        img = Image.open("drawn_char.eps").convert('L')
        img = ImageOps.invert(img)
        img = img.resize((28, 28))
        img_array = np.array(img)
        predict_image(img_array)
        draw_window.destroy()

    def clear_canvas():
        canvas.delete("all")

    canvas.bind('<B1-Motion>', draw)
    canvas.bind('<ButtonRelease-1>', reset)

    button_frame = tk.Frame(draw_window, bg="#f5f5f5")
    button_frame.pack(pady=5)

    tk.Button(button_frame, text="Predict", width=10, command=save_canvas, font=FONT).pack(side='left', padx=5)
    tk.Button(button_frame, text="Clear", width=10, command=clear_canvas, font=FONT).pack(side='left', padx=5)

# Webcam Capture
def capture_webcam():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        messagebox.showerror("Error", "Cannot access webcam.")
        return
    ret, frame = cap.read()
    cap.release()

    if ret:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (28, 28))
        predict_image(resized)
    else:
        messagebox.showerror("Error", "Failed to capture image.")

# Heading Label
tk.Label(root, text="EMNIST Character Classifier", font=("Helvetica", 20, "bold"),
         bg="#f5f5f5", fg="#333").pack(pady=30)

# Buttons
button_style = {'width': 30, 'font': FONT, 'bg': '#007acc', 'fg': 'white', 'activebackground': '#005c99', 'bd': 0}

tk.Button(root, text=" Upload Image", command=upload_image, **button_style).pack(pady=10)
tk.Button(root, text=" Draw Character", command=open_draw_canvas, **button_style).pack(pady=10)
tk.Button(root, text=" Capture from Webcam", command=capture_webcam, **button_style).pack(pady=10)
tk.Button(root, text=" Show Prediction History", command=show_history, **button_style).pack(pady=10)
tk.Button(root, text=" Exit", command=root.quit, **button_style).pack(pady=30)

# Status Bar
status_bar = tk.Label(root, textvariable=status_var, relief=tk.SUNKEN, anchor='w',
                      font=("Helvetica", 11), bg="#e6e6e6")
status_bar.pack(side=tk.BOTTOM, fill=tk.X)

root.mainloop()
