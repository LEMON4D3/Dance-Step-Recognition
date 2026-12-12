import streamlit as st
import pandas as pd

from pathlib import Path
from UI.function import clearVideo

PAGE_TITLE = "Lovelace"
st.set_page_config(page_title=PAGE_TITLE, layout="wide")

class UI:

    def __init__(self):
        self.model = None
        self.isAnalyzing = False
        self.predictedDanceMove = ['lateral side step', 'alternating knee lift', 'step-touch with arm raise', 'unsupported'][3]
        self.confidenceScore = "N/A"

        self.educationalInterpretation = {
            'lateral side step': "The lateral side step is a dance move that involves stepping to the side in a rhythmic manner. It is often used in various dance styles and can be performed with different arm movements.",
            'alternating knee lift': "The alternating knee lift is a dance move that involves lifting the knees alternately while maintaining a steady rhythm. This move is commonly seen in aerobic dance routines and helps improve coordination and balance.",
            'step-touch with arm raise': "The step-touch with arm raise is a dance move that combines a side step with a touch of the foot and an arm raise. It is often used in line dancing and fitness dance routines, providing a full-body workout while enhancing rhythm and timing.",
            'unsupported': "The uploaded video does not match any of the supported dance moves. Please ensure that the video is a 2.0-4.0 second MP4 clip featuring a single front-facing visible performer performing one of the supported dance moves: lateral side step, alternating knee lift, or step-touch with arm raise."
        }

        cssPath = Path(__file__).with_name("style.css")
        css = cssPath.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

        self.InitUI()
        

    def InitUI(self):
        self.leftCol, self.rightCol = st.columns([1, 2], gap="medium")

        self.LeftColumn()
        self.RightColumn()
        self.Footer()


    # LEFT COLUMN
    def LeftColumn(self):
        with self.leftCol:
            with st.container(border=True):
                st.write("Trained Random Forest Classifier")
                self.model = st.file_uploader("Upload Model", type=['pkl'])

    # RIGHT COLUMN
    def RightColumn(self):
        with self.rightCol:
            leftCol, rightCol = st.columns(2)

            with leftCol:
                # Model Card
                with st.container(border=True):
                    with st.container(key="modelCardTitle"):
                        st.header("Upload & Preview Dance Video Clip")

                    st.header("Project & Input Scope") 
                    st.markdown("**Supported:** \nLateral side step \nAlternating knee lift \nStep-touch with arm raise")
                    st.markdown("**Acceptance Policy:** \n2.0-4.0 second MP4 video clips, single front-facing visible performer")                    

                    videoSlot = st.empty()

                    self.inputVideo = st.file_uploader("Upload sample video", type=['.mp4'], accept_multiple_files=False, key="inputVideo")
                    with videoSlot.container():
                        if self.inputVideo is None:
                            st.info("Your MP4 preview will appear here after you upload a video.")
                        else:
                            st.video(self.inputVideo)
                    
                    canAnalyze = self.inputVideo is not None and self.model is not None
                    if st.button(
                        "Analyze Dance Clip",
                        type="primary",
                        use_container_width=True,
                        disabled = not canAnalyze
                    ):
                        self.isAnalyzing = True
                        st.info("Analyzing dance clip... (this may take a few seconds)")

            
            with rightCol:
                # Model Inference & Prediction
                with st.container(border=True):
                    with st.container(key="predictionCardTitle"):
                        st.header("Model Inference & Prediction")

                    with st.container(border=True):
                        st.markdown("**Uniform Sampling** (8 frames)")

                    with st.container(border=True):
                        st.markdown("**Classification Result**")
                        st.markdown(f"**Predicted Dance Move: {self.predictedDanceMove}**")
                        st.markdown(f"**Confidence Score:** {self.confidenceScore if hasattr(self, 'confidenceScore') else 'N/A'}")

                        st.divider()

                        st.markdown("**Educational Interpretation**")
                        st.markdown(f"{self.educationalInterpretation.get(self.predictedDanceMove, 'N/A')}")

                    if st.button(
                        "Flag for Manual Review",
                        type="secondary",
                        use_container_width=True,
                        disabled = self.predictedDanceMove == 'unsupported'
                    ):
                        st.info("Flagged for manual review. Thank you for your feedback!")

                # Session Prediction History
                with st.container(border=True):
                    with st.container(key="listCardTitle"):
                        st.header("Session Prediction History")

                    columns = [
                        'Timestamp',
                        'Clip Filename',
                        'Predicted Dance Move',
                        'Duration',
                        'Status',
                    ]

                    history = st.session_state.get('predictionHistory', [])
                    historyDf = pd.DataFrame(history, columns=columns)
                    st.dataframe(historyDf, use_container_width=True, hide_index=True)

                    if st.button(
                        "Clear History",
                        type="secondary",
                        use_container_width=True,
                        disabled = len(history) == 0
                    ):
                        st.session_state['predictionHistory'] = []
                        clearVideo("inputVideo")
                        st.info("Prediction history cleared.")

    def Footer(self):
        with st.container():
            st.markdown("""
            <div class="app-footer">
                <span>Lovelace</span>
                <span>Aliven, Belisario, Gepitulan, Labang, Lagunsad</span>
            </div>
            """, unsafe_allow_html=True)

def UIMain():
    ui = UI()
