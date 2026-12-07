import streamlit as st

st.title("Microphone Test")

st.write("Please record a short sentence.")

audio = st.audio_input("Record your voice")

if audio is not None:
    st.success("Recording received!")

    st.write("Audio size:", len(audio.getvalue()))

    st.audio(audio)

    st.download_button(
        "Download recording",
        data=audio.getvalue(),
        file_name="test.wav",
        mime="audio/wav"
    )
