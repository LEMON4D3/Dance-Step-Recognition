import streamlit as st
import pandas as pd
import os
import tempfile

from pathlib import Path
from UI.function import clearVideo
from Function.function import run_manual_test

PAGE_TITLE = "Lovelace"
st.set_page_config(page_title=PAGE_TITLE, layout="wide")

class UI:

    def __init__(self):
        self.model = None
        self.isAnalyzing = False
        self.result = None

        self.educationalInterpretations = {
            "lateral side step": "A rhythmic side-to-side step that shifts weight laterally.",
            "alternating knee lift": "Alternately lift each knee while keeping a steady rhythm and balance.",
            "step touch with arm raise": "Step to the side, bring the other foot in to touch, and coordinate an arm raise.",
            "unsupported": "The clip was not identified as one of the supported dance moves.",
            "human_review": "The prediction confidence was below the threshold, so this clip needs manual review.",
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
                st.markdown(
                    "<h3 style='text-align: center;'>System Scope & Policy</h3>",
                    unsafe_allow_html=True
                )

                st.markdown(
                    "<hr style='margin: 0.3rem 0;'>",
                    unsafe_allow_html=True
                )

                st.markdown("**Supported Classes (3):**")
                st.markdown(
                    "- `ALTERNATING KNEE LIFT`\n"
                    "- `LATERAL SIDE STEP`\n"
                    "- `STEP TOUCH WITH ARM RAISE`"
                )

                st.markdown("**Accepted Input Rules:**")
                st.markdown(
                    "- **Format:** Single `.mp4` clip (~2–4 sec)\n"
                    "- **Subject:** 1 front-facing, fully visible performer\n"
                    "- **Tracking:** ≥ 6 of 8 sampled frames valid\n"
                    f"- **Confidence Gate:** ≥ `{.80:.0%}` (else flagged *Unknown*)"
                )

                st.markdown("**System Boundaries:**")
                st.markdown(
                    "- Whole-clip classification only (no frame-by-frame labels)\n"
                    "- Corrupt/short/untracked clips auto-reject (*Invalid Clip*)\n"
                    "- Off-policy moves can be flagged for *Manual Review*\n"
                    "- Excludes live video, multi-person, or form grading"
                )

    # RIGHT COLUMN
    def RightColumn(self):
        with self.rightCol:
            leftCol, rightCol = st.columns(2)

            with leftCol:
                # Model Card
                with st.container(border=True):
                    with st.container(key="modelCardTitle"):
                        st.header("Upload & Preview Dance Video Clip")

                    videoSlot = st.empty()

                    def clearAnalysisResult():
                        st.session_state.pop("analysis_result", None)
                    
                    self.inputVideo = st.file_uploader(
                        "Upload sample video", 
                        type=['.mp4'], 
                        accept_multiple_files=False, 
                        key="inputVideo",
                        on_change=clearAnalysisResult,
                    )
                    
                    with videoSlot.container():
                        if self.inputVideo is None:
                            st.info("Your MP4 preview will appear here after you upload a video.")
                        else:
                            st.video(self.inputVideo)
                    
                    uploaded_video = self.inputVideo
                    if uploaded_video is None:
                        st.session_state.pop("analysis_result", None)
                        
                    canAnalyze = uploaded_video is not None

                    if st.button(
                        "Analyze Dance Clip",
                        type="primary",
                        use_container_width=True,
                        disabled=not canAnalyze
                    ):
                        if uploaded_video is not None:
                            with st.spinner("Analyzing dance clip..."):
                                with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp_video:
                                    temp_video.write(uploaded_video.getvalue())
                                    video_path = temp_video.name

                                try:
                                    st.session_state["analysis_result"] = run_manual_test(video_path)
                                finally:
                                    os.unlink(video_path)

            
            with rightCol:

                # Model Inference & Prediction
                result = st.session_state.get("analysis_result")
                if result is None:
                    st.info("After analyzing a video clip, the model's inference and prediction results will appear here.")
                else:
                    with st.container(border=True):
                        if result['status'] == 'Error':
                            st.error(result['message'])
                        
                        with st.container(key="predictionCardTitle"):
                            st.header("Model Inference & Prediction")

                        if result['status'] == 'Success':
                            with st.container(border=True):
                                st.markdown("**Uniform Sampling** (8 frames)")
                                st.image(
                                    result["grid_path"],
                                    caption="8 uniformly sampled frames",
                                    width="stretch",
                                )

                        with st.container(border=True):
                            st.markdown("<p><strong>Classification Result</strong></p>", unsafe_allow_html=True)
                            st.markdown(f"Predicted Dance Move: {result['label']}")
                            st.markdown(f"Confidence Score: {result['confidence']:.2%}")

                            st.markdown(
                                "<hr style='margin: 0.3rem 0;'>",
                                unsafe_allow_html=True
                            )

                            st.markdown("<p><strong>Educational Interpretation</strong></p>", unsafe_allow_html=True)
                            label = str(result.get("label", "")).strip().casefold().replace("-", " ")
                            st.write(
                                self.educationalInterpretations.get(
                                    label, "No interpretation is available for this prediction."
                                )
                            )

                        if st.button(
                            "Flag for Manual Review",
                            type="secondary",
                            use_container_width=True,
                            disabled = result['label'] == 'human_review'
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
