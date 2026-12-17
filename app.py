
import os
import tempfile

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Violence Detection in Videos",
    page_icon="🎥",
    layout="centered"
)

st.title("🎥 Violence Detection in Videos")

st.write(
    "Upload a video to analyze sampled frames for potential violence."
)


# --------------------------------------------------
# 2. MODEL PATH AND LOADING
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "violence_detection_model.keras"
)


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={
            "preprocess_input": preprocess_input
        },
        compile=False
    )


if not os.path.exists(MODEL_PATH):
    st.error(
        f"Model file not found: {MODEL_PATH}"
    )
    st.stop()

try:
    with st.spinner("Loading AI model..."):
        model = load_model()

    st.success("AI model loaded successfully!")

except Exception as error:
    st.error(f"Could not load the model: {error}")
    st.stop()


# --------------------------------------------------
# 3. VIDEO UPLOAD
# --------------------------------------------------

uploaded_video = st.file_uploader(
    "Choose a video",
    type=["mp4", "avi", "mov", "mkv"]
)


# --------------------------------------------------
# 4. VIDEO ANALYSIS
# --------------------------------------------------

if uploaded_video is not None:

    st.video(uploaded_video)

    if st.button("Analyze Video", type="primary"):

        temp_path = None
        cap = None

        try:
            # Save the uploaded video temporarily
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=os.path.splitext(
                    uploaded_video.name
                )[1]
            ) as temp_file:

                temp_file.write(
                    uploaded_video.getvalue()
                )

                temp_path = temp_file.name

            # Open the video
            cap = cv2.VideoCapture(temp_path)

            if not cap.isOpened():
                st.error(
                    "Unable to open the video. "
                    "Please try another video."
                )
                st.stop()

            fps = cap.get(cv2.CAP_PROP_FPS)

            total_frames = int(
                cap.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            if fps <= 0 or total_frames <= 0:
                st.error(
                    "Could not read video information. "
                    "Please try another video."
                )
                st.stop()

            duration = total_frames / fps

            # Sample approximately one frame per second
            sample_interval = max(1, int(fps))

            scores = []
            frame_no = 0

            st.subheader("Analyzing Video")

            progress_bar = st.progress(0)
            status_text = st.empty()

            # Process the video frame by frame
            while True:

                success, frame = cap.read()

                if not success:
                    break

                # Analyze selected frames
                if frame_no % sample_interval == 0:

                    status_text.write(
                        f"Analyzing frame {frame_no + 1} "
                        f"of {total_frames} "
                        f"({frame_no / fps:.1f}s / "
                        f"{duration:.1f}s)"
                    )

                    # OpenCV uses BGR; the model expects RGB
                    frame_rgb = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    )

                    # Resize to the model's expected input size
                    frame_rgb = cv2.resize(
                        frame_rgb,
                        (224, 224)
                    )

                    batch = np.expand_dims(
                        frame_rgb.astype(np.float32),
                        axis=0
                    )

                    # Apply ResNet50 preprocessing
                    batch = preprocess_input(batch)

                    # Predict the frame
                    prediction = model.predict(
                        batch,
                        verbose=0
                    )

                    score = float(prediction[0][0])
                    scores.append(score)

                frame_no += 1

                # Update progress continuously
                progress_bar.progress(
                    min(frame_no / total_frames, 1.0)
                )

            cap.release()
            cap = None

            progress_bar.progress(1.0)
            status_text.write("Video analysis completed!")

            # ------------------------------------------
            # 5. DISPLAY RESULTS
            # ------------------------------------------

            if not scores:

                st.error(
                    "No frames could be analyzed."
                )

            else:

                average_score = float(
                    np.mean(scores)
                )

                violent_frames = sum(
                    score >= 0.5 for score in scores
                )

                nonviolent_frames = (
                    len(scores) - violent_frames
                )

                st.divider()
                st.subheader("Analysis Results")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Frames analyzed",
                        len(scores)
                    )

                with col2:
                    st.metric(
                        "Video duration",
                        f"{duration:.1f} sec"
                    )

                st.metric(
                    "Average violence score",
                    f"{average_score * 100:.1f}%"
                )

                st.write(
                    f"Frames classified as potentially violent: "
                    f"{violent_frames}"
                )

                st.write(
                    f"Frames classified as non-violent: "
                    f"{nonviolent_frames}"
                )

                if average_score >= 0.5:

                    st.warning(
                        "⚠️ Potential violence detected "
                        "in the sampled frames."
                    )

                else:

                    st.success(
                        "✅ Sampled frames were mostly "
                        "classified as non-violent."
                    )

                st.caption(
                    "This is an experimental frame-based prediction. "
                    "It may produce false positives or false negatives "
                    "and does not definitively classify the entire video."
                )

        except Exception as error:

            st.error(
                f"Video analysis failed: {error}"
            )

        finally:

            if cap is not None:
                cap.release()

            if (
                temp_path is not None
                and os.path.exists(temp_path)
            ):
                os.remove(temp_path)
