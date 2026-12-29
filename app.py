"""Streamlit demo: upload a video, get people counts, line crossings and dwell times.

Run with:  streamlit run app.py
"""
import tempfile

import pandas as pd
import streamlit as st

st.set_page_config(page_title="CCTV Analytics", layout="wide")
st.title("CCTV Analytics with YOLO")
st.caption("Upload a video. The app detects and tracks people, counts line crossings, "
           "and measures how long people stay in a zone.")

with st.sidebar:
    st.header("Settings")
    conf = st.slider("Detection confidence", 0.1, 0.9, 0.3, 0.05)
    line_y = st.slider("Counting line height (0 = top, 1 = bottom)", 0.1, 0.9, 0.5, 0.05)
    max_seconds = st.number_input("Only process the first N seconds (0 = all)", 0, 3600, 20)

uploaded = st.file_uploader("Choose a video", type=["mp4", "avi", "mov", "mkv"])

if uploaded and st.button("Run analytics", type="primary"):
    from analyze_video import analyze  # heavy imports only after the button is pressed

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(uploaded.read())
        video_path = tmp.name
    out_path = video_path.replace(".mp4", "_annotated.mp4")

    bar = st.progress(0.0, text="Loading the model and processing the video...")
    try:
        max_frames = int(max_seconds * 25) if max_seconds else None
        summary, per_person, per_second, frames = analyze(
            video_path, out_path, conf=conf, line_y=line_y,
            max_frames=max_frames, progress=lambda p: bar.progress(p),
        )
    except Exception as error:  # show a friendly message instead of a crash
        st.error(f"Something went wrong: {error}")
        st.stop()
    bar.empty()

    cols = st.columns(4)
    cols[0].metric("Unique people", summary["unique_people"])
    cols[1].metric("Crossed line (in / out)", f"{summary['crossed_line_in']} / {summary['crossed_line_out']}")
    cols[2].metric("Peak people in zone", summary["peak_people_in_zone"])
    cols[3].metric("Avg time in zone (s)", summary["avg_dwell_seconds"])

    st.subheader("People in view over time")
    st.line_chart(pd.Series(per_second, name="people"))

    if frames:
        st.subheader("Sample frames")
        for col, frame in zip(st.columns(len(frames)), frames):
            col.image(frame, use_container_width=True)

    if not per_person.empty:
        st.subheader("Time spent in zone, per person")
        st.dataframe(per_person, use_container_width=True)

    with open(out_path, "rb") as f:
        st.download_button("Download annotated video", f, "annotated.mp4", "video/mp4")
elif not uploaded:
    st.info("Upload a video to begin. Use a short clip first, because processing runs on your computer's CPU.")
