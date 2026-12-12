import streamlit as st

def clearVideo(key):
    st.session_state[key] = None