from datetime import datetime

import cv2
import streamlit as st
import pandas as pd
import os
import tempfile

from pathlib import Path
from Function.function import run_manual_test

PAGE_TITLE = "Lovelace"
st.set_page_config(page_title=PAGE_TITLE, layout="wide")

class UI:

    # ====
    # INITIALIZATION
    # ====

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

    # ====
    # RESET STATES
    # ===

    def clear_result_on_upload(self):
        st.session_state.pop("analysis_result", None)
        st.session_state.pop("restored_history_video", None)
        st.session_state.pop("restored_history_filename", None)
        st.session_state.pop("current_history_index", None)

    def clear_analysis_and_upload(self):
        st.session_state.pop("analysis_result", None)
        st.session_state.pop("restored_history_video", None)
        st.session_state.pop("restored_history_filename", None)
        st.session_state.pop("current_history_index", None)
        st.session_state["upload_version"] += 1

    def clear_history(self):
        st.session_state["predictionHistory"] = []
        self.clear_analysis_and_upload()

    # ===
    # COLUMN
    # ===

    ### LEFT COLUMN
    def LeftColumn(self):
        with self.leftCol:
            ## System Scope & Policy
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
                    f"- **Confidence Gate:** ≥ `{.80:.0%}` (else flagged **Manual Review**)"
                )

                st.markdown("**System Boundaries:**")
                st.markdown(
                    "- Whole-clip classification only (no frame-by-frame labels)\n"
                    "- Corrupt/short/untracked clips auto-reject (*Invalid Clip*)\n"
                    "- Off-policy moves can be flagged for *Manual Review*\n"
                    "- Excludes live video, multi-person, or form grading"
                )

    ### RIGHT COLUMN
    def RightColumn(self):
        st.session_state.setdefault("predictionHistory", [])

        with self.rightCol:
            leftCol, rightCol = st.columns(2)

            with leftCol:

                ## Model Card
                with st.container(border=True):
                    with st.container(key="modelCardTitle"):
                        st.header("Upload & Preview Dance Video Clip")

                    # Video Upload & Analyze
                    videoSlot = st.empty()

                    st.session_state.setdefault("upload_version", 0)
                    self.inputVideo = st.file_uploader(
                        "Upload sample video", 
                        type=['.mp4'], 
                        accept_multiple_files=False, 
                        key=f"inputVideo_{st.session_state['upload_version']}",
                        on_change=self.clear_result_on_upload,
                    )
                    
                    restored_video = st.session_state.get("restored_history_video")

                    # Video Container
                    with videoSlot.container():
                        if restored_video is not None:
                            st.video(restored_video)
                            st.caption(st.session_state.get("restored_history_filename", "History clip"))
                        elif self.inputVideo is None:
                            st.info("Your MP4 preview will appear here after you upload a video.")
                        else:
                            st.video(self.inputVideo)
                    
                    uploaded_video = self.inputVideo
                        
                    canAnalyze = uploaded_video is not None

                    # Analyze Button
                    if st.button(
                        "Analyze Dance Clip",
                        type="primary",
                        use_container_width=True,
                        disabled=not canAnalyze
                    ):
                        if uploaded_video is not None:
                            with st.spinner("Analyzing dance clip..."):
                                with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp_video:
                                    video_bytes = uploaded_video.getvalue()
                                    temp_video.write(video_bytes)
                                    
                                    video_path = temp_video.name

                                try:
                                    capture = cv2.VideoCapture(video_path)
                                    try:
                                        fps = capture.get(cv2.CAP_PROP_FPS)
                                        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
                                    finally:
                                        capture.release()

                                    duration = f"{frame_count / fps:.2f}s" if fps > 0 and frame_count > 0 else "Unknown"
                                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                                    result = run_manual_test(video_path)
                                    st.session_state["analysis_result"] = result

                                    st.session_state["predictionHistory"].insert(0, {
                                        "Timestamp": timestamp,
                                        "Clip Filename": uploaded_video.name,
                                        "Predicted Dance Move": result.get("label", "N/A"),
                                        "Duration": duration,
                                        "Status": result.get("status", "Error"),
                                        "_result": result,
                                        "_video_bytes": video_bytes,
                                    })
                                    st.session_state["current_history_index"] = 0
                                    st.session_state.pop("loaded_history_index", None)
                                finally:
                                    os.unlink(video_path)

            
            with rightCol:

                ## Model Inference & Prediction
                result = st.session_state.get("analysis_result")
                if result is None:
                    st.info("After analyzing a video clip, the model's inference and prediction results will appear here.")
                else:
                    with st.container(border=True):
                        if result['status'] == 'Error':
                            st.error(result['message'])
                        
                        with st.container(key="predictionCardTitle"):
                            st.header("Model Inference & Prediction")

                        # DATA SAMPLING VISUALIZATION
                        if result['status'] == 'Success':
                            with st.container(border=True):
                                st.markdown("**Uniform Sampling** (8 frames)")
                                st.image(
                                    result["grid_path"],
                                    caption="8 uniformly sampled frames",
                                    width="stretch",
                                )

                        # PREDICTION RESULTS
                        with st.container(border=True):
                            st.markdown("<p><strong>Classification Result</strong></p>", unsafe_allow_html=True)
                            st.markdown(f"Predicted Dance Move: {result['label']}")
                            st.markdown(f"Confidence Score: {result['confidence']:.2%}")

                            st.markdown(
                                "<hr style='margin: 0.3rem 0;'>",
                                unsafe_allow_html=True
                            )

                            # EDUCATIONAL INTERPRETATION
                            st.markdown("<p><strong>Educational Interpretation</strong></p>", unsafe_allow_html=True)
                            label = str(result.get("label", "")).strip().casefold().replace("-", " ")
                            st.write(
                                self.educationalInterpretations.get(
                                    label, "No interpretation is available for this prediction."
                                )
                            )

                        # FLAG FOR MANUAL REVIEW BUTTON
                        if st.button(
                            "Flag for Manual Review",
                            type="secondary",
                            use_container_width=True,
                            disabled=(
                                result.get("label") == "human_review"
                                or result.get("manual_review_flagged", False)
                            )
                        ):
                            updated_result = dict(st.session_state["analysis_result"])
                            updated_result["original_label"] = updated_result.get("label", "N/A")
                            updated_result["label"] = "Flag for Manual Review"
                            updated_result["status"] = "Manual Review"
                            updated_result["manual_review_flagged"] = True

                            st.session_state["analysis_result"] = updated_result

                            index = st.session_state.get("current_history_index")
                            if index is not None:
                                entry = st.session_state["predictionHistory"][index]
                                entry["Predicted Dance Move"] = updated_result["label"]
                                entry["Status"] = updated_result["status"]
                                entry["_result"] = updated_result

                            st.rerun()

                        # CLEAR ANALYSIS RESULT BUTTON
                        st.button(
                            "Clear Analysis Result",
                            type="secondary",
                            use_container_width=True,
                            on_click=self.clear_analysis_and_upload,
                        )

                ## Session Prediction History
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

                    # TABLE CREATION
                    history = st.session_state.get('predictionHistory', [])
                    historyDf = pd.DataFrame(history, columns=columns)
                    selection = st.dataframe(
                        historyDf,
                        use_container_width=True,
                        hide_index=True,
                        key="history_table",
                        on_select="rerun",
                        selection_mode="single-row",
                    )

                    # RESTORE SELECTED CLIP BUTTON
                    if st.button(
                        "Restore Selected Clip",
                        type="secondary",
                        use_container_width=True,
                        disabled = not selection.selection.rows
                    ):
                        if selection.selection.rows:
                            selected_index = selection.selection.rows[0]
                            st.session_state["current_history_index"] = selected_index
                            selected = history[selected_index]
                            st.session_state["analysis_result"] = selected["_result"]
                            st.session_state["restored_history_video"] = selected["_video_bytes"]
                            st.session_state["restored_history_filename"] = selected["Clip Filename"]
                            st.session_state["loaded_history_index"] = selected_index
                            st.session_state["upload_version"] += 1
                            st.rerun()

                    # CLEAR HISTORY BUTTON
                    st.button(
                        "Clear History",
                        type="secondary",
                        use_container_width=True,
                        disabled = len(history) == 0,
                        on_click=self.clear_history
                    )

    # ====
    # FOOTER
    # ====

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
