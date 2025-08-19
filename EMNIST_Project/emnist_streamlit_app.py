# # emnist_streamlit_app.py

# import streamlit as st
# import numpy as np
# import cv2
# import tensorflow as tf
# from tensorflow.keras.models import load_model
# from PIL import Image, ImageOps
# import tempfile
# import os
# from collections import deque
# from streamlit_drawable_canvas import st_canvas

# # Load your trained EMNIST model without optimizer state
# model = load_model("emnist_cnn_model.keras", compile=False)

# # EMNIST character classes
# characters = [
#     '0','1','2','3','4','5','6','7','8','9',
#     'A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z',
#     'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p','q','r','s','t','u','v','w','x','y','z']

# # History queue
# prediction_history = deque(maxlen=5)

# # For uploaded and webcam images (minimal preprocessing)
# def preprocess_clean_emnist_image(image):
#     gray = image.convert('L')
#     img_array = np.array(gray).astype(np.uint8)
#     _, bw_img = cv2.threshold(img_array, 100, 255, cv2.THRESH_BINARY_INV)
#     return segment_characters(bw_img)

# # For Draw mode images (extra enhancement)
# def preprocess_drawn_image(image):
#     gray = image.convert('L')
#     img_array = np.array(gray).astype(np.uint8)
#     _, bw_img = cv2.threshold(img_array, 100, 255, cv2.THRESH_BINARY_INV)
#     bw_img = cv2.dilate(bw_img, np.ones((3, 3), np.uint8), iterations=1)
#     return segment_characters(bw_img)

# # Pad and resize extracted characters
# def segment_characters(bw_img):
#     contours, _ = cv2.findContours(bw_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#     segmented_chars = []
#     for cnt in sorted(contours, key=lambda ctr: cv2.boundingRect(ctr)[0]):
#         x, y, w, h = cv2.boundingRect(cnt)
#         if w > 5 and h > 5:
#             roi = bw_img[y:y + h, x:x + w]
#             square = make_square_canvas(roi)
#             resized = cv2.resize(square, (28, 28), interpolation=cv2.INTER_AREA)
#             normalized = tf.keras.utils.normalize(resized, axis=1)
#             segmented_chars.append(normalized.reshape(1, 28, 28, 1))
#     return segmented_chars

# # Center character in square canvas
# def make_square_canvas(img):
#     h, w = img.shape
#     size = max(h, w)
#     square = np.zeros((size, size), dtype=np.uint8)
#     if h > w:
#         offset = (h - w) // 2
#         square[:, offset:offset + w] = img
#     else:
#         offset = (w - h) // 2
#         square[offset:offset + h, :] = img
#     return square

# # Predict a list of character images
# def predict_characters(segmented_images):
#     results = []
#     for img in segmented_images:
#         pred = model.predict(img, verbose=0)
#         results.append(characters[np.argmax(pred[0])])
#     return results

# # Streamlit Interface
# st.set_page_config(page_title="EMNIST Character Recognition", layout="centered")
# st.title(" EMNIST Character Recognition")

# option = st.radio("Choose Input Mode:", ("Upload Image", "Draw Image", "Use Webcam"))

# prediction_output = ""

# if option == "Upload Image":
#     uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
#     if uploaded_file is not None:
#         image = Image.open(uploaded_file)
#         st.image(image, caption="Uploaded Image", use_container_width=True)
#         segments = preprocess_clean_emnist_image(image)
#         if segments:
#             predictions = predict_characters(segments)
#             prediction_output = ''.join(predictions)
#             prediction_history.appendleft(prediction_output)
#             st.success(f"Predicted Text: {prediction_output}")
#         else:
#             st.error("No characters found in the image.")

# elif option == "Draw Image":
#     st.write("Draw characters (one or more) below:")
#     canvas_result = st_canvas(
#         fill_color="#000000",
#         stroke_width=8,
#         background_color="#FFFFFF",
#         height=280,
#         width=560,
#         drawing_mode="freedraw",
#         key="canvas",
#     )

#     if canvas_result.image_data is not None and st.button("Predict Drawing"):
#         canvas_img = canvas_result.image_data
#         canvas_img = (canvas_img[:, :, :3] * 255).astype(np.uint8)
#         gray = cv2.cvtColor(canvas_img, cv2.COLOR_RGB2GRAY)
#         _, bw_img = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)
#         bw_pil = Image.fromarray(bw_img)
#         segments = preprocess_drawn_image(bw_pil)

#         if segments:
#             predictions = predict_characters(segments)
#             prediction_output = ''.join(predictions)
#             prediction_history.appendleft(prediction_output)
#             st.success(f"Predicted Text: {prediction_output}")
#         else:
#             st.error("No characters found.")

# elif option == "Use Webcam":
#     img_file_buffer = st.camera_input("Take a photo")
#     if img_file_buffer is not None:
#         image = Image.open(img_file_buffer)
#         st.image(image, caption="Captured Image", use_container_width=True)
#         segments = preprocess_clean_emnist_image(image)
#         if segments:
#             predictions = predict_characters(segments)
#             prediction_output = ''.join(predictions)
#             prediction_history.appendleft(prediction_output)
#             st.success(f"Predicted Text: {prediction_output}")
#         else:
#             st.error("No characters found in the image.")

# # Show previous predictions
# if prediction_history:
#     st.subheader("Previous 5 Predictions")
#     for i, pred in enumerate(list(prediction_history)):
#         st.write(f"{i+1}. {pred}")
