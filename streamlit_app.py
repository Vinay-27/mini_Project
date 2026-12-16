
import streamlit as st
import cv2
import numpy as np

st.set_page_config(
    page_title="Live Face Mask Detection",
    page_icon="😷",
    layout="centered"
)

st.title("😷 Live Face Mask Detection")
st.write("Detect whether a person is wearing a face mask.")

@st.cache_resource
def load_detector():
    from backend.app import detect_masks
    return detect_masks

st.info(
    "Use your webcam to capture a photo, "
    "or upload an image for mask detection."
)

camera_tab, upload_tab = st.tabs(
    ["📷 Webcam", "📁 Upload Image"]
)

with camera_tab:
    camera_image = st.camera_input("Take a picture")

with upload_tab:
    uploaded_image = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"]
    )

image_file = camera_image if camera_image is not None else uploaded_image

if image_file is not None:

    file_bytes = np.frombuffer(
        image_file.getvalue(),
        np.uint8
    )

    image = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    if image is None:
        st.error("Could not read the image.")
    else:
        try:
            with st.spinner("Loading model and detecting faces..."):
                detect_masks = load_detector()
                annotated_image, detections = detect_masks(image)

            result_image = cv2.cvtColor(
                annotated_image,
                cv2.COLOR_BGR2RGB
            )

            st.subheader("Detection Result")
            st.image(
                result_image,
                caption="Face Mask Detection",
                use_container_width=True
            )

            st.subheader("Detected Faces")

            if detections:
                for index, detection in enumerate(detections, 1):
                    label = detection["label"]
                    confidence = detection["confidence"]

                    st.write(
                        f"Face {index}: **{label}** "
                        f"({confidence * 100:.2f}%)"
                    )
            else:
                st.warning("No faces detected.")

        except Exception as error:
            st.error(f"Detection failed: {error}")

